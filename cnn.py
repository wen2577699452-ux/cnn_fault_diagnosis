from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch.utils.data import DataLoader, Dataset, Subset

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# =========================
# 1. 基本参数设置
# =========================

# 默认：脚本所在目录下的 Dataset/（与仓库中文件夹名一致）
DATA_ROOT = Path(__file__).resolve().parent / "Dataset"
EPOCHS = 50
TRAIN_BATCH_SIZE = 16
TEST_BATCH_SIZE = 64
LEARNING_RATE = 1e-3
# 独立测试集占比（按「分组」计数，分层划分）
HELD_OUT_TEST_SIZE = 0.2
SEED = 42
# 训练池内再划分监控集（按分组分层），仅用于早停估计 best_epoch；与留出测试集无关。
INNER_ES_GROUP_TEST_SIZE = 0.15
INNER_ES_SPLIT_SEED = SEED + 1337

NUM_CLASSES = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


CLASS_TO_LABEL = {
    "CRDC": 0,  # 尖端放电
    "SFDC": 1,  # 沿面放电
    "ITDC": 2,  # 匝间放电
    "FLDC": 3,  # 悬浮放电
}

LABEL_TO_CLASS = {
    0: "尖端放电",
    1: "沿面放电",
    2: "匝间放电",
    3: "悬浮放电",
}

# English labels for matplotlib figures (avoid CJK font / garbling in PNG)
CLASS_NAMES_EN = ("CRDC", "SFDC", "ITDC", "FLDC")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sample_group_id(file_path: Path) -> str:
    """
    分组 ID，用于分组划分：同一 ID 的样本不会同时出现在训练与测试（或 CV 的不同折）。
    当前规则：「类别目录名 + 文件名去扩展名」。若同一设备多文件且共享前缀，
    可将 stem 解析为设备号后返回统一键。
    """
    return f"{file_path.parent.name}::{file_path.stem}"


def stratified_group_train_test_indices(
    labels: np.ndarray,
    groups: np.ndarray,
    test_size: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """按 group 分层留出测试集；组内标签必须一致。"""
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    g_to_indices: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        g_to_indices[str(g)].append(i)

    unique_g: list[str] = []
    y_g: list[int] = []
    for g, idxs in g_to_indices.items():
        labs = labels[idxs]
        u = np.unique(labs)
        if len(u) != 1:
            raise ValueError(f"同一分组下类别不一致: group={g!r}, labels={labs.tolist()}")
        unique_g.append(g)
        y_g.append(int(u[0]))

    unique_g_arr = np.array(unique_g)
    y_g_arr = np.array(y_g)
    g_train, g_test = train_test_split(
        unique_g_arr,
        test_size=test_size,
        stratify=y_g_arr,
        random_state=random_state,
    )
    set_tr = set(g_train)
    set_te = set(g_test)
    train_indices = np.array([i for i, g in enumerate(groups) if str(g) in set_tr])
    test_indices = np.array([i for i, g in enumerate(groups) if str(g) in set_te])
    return train_indices, test_indices


# =========================
# 2. 数据集定义
# =========================


class STFTMatrixDataset(Dataset):
    """
    用于读取 STFT 后的 64×64 二维矩阵。
    支持 .npy、.csv、.txt 文件。
    每个样本最终转换为 1×64×64 的单通道张量。
    """

    def __init__(self, data_root: str | Path):
        self.samples: list[Path] = []
        self.labels: list[int] = []

        data_root = Path(data_root)

        for class_name, label in CLASS_TO_LABEL.items():
            class_dir = data_root / class_name

            if not class_dir.exists():
                raise FileNotFoundError(f"找不到类别文件夹: {class_dir}")

            files: list[Path] = []
            files.extend(class_dir.glob("*.npy"))
            files.extend(class_dir.glob("*.csv"))
            files.extend(class_dir.glob("*.txt"))

            for file_path in files:
                self.samples.append(file_path)
                self.labels.append(label)

        if len(self.samples) == 0:
            raise RuntimeError("没有读取到任何样本，请检查 dataset 文件夹结构。")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        file_path = self.samples[index]
        label = self.labels[index]

        if file_path.suffix == ".npy":
            matrix = np.load(file_path)
        elif file_path.suffix in [".csv", ".txt"]:
            matrix = np.loadtxt(file_path, delimiter=",")
        else:
            raise ValueError(f"不支持的文件格式: {file_path}")

        matrix = matrix.astype(np.float32)

        if matrix.shape != (64, 64):
            raise ValueError(f"{file_path} 的尺寸是 {matrix.shape}，不是 64×64。")

        min_value = matrix.min()
        max_value = matrix.max()

        if max_value - min_value > 1e-8:
            matrix = (matrix - min_value) / (max_value - min_value)
        else:
            matrix = np.zeros_like(matrix, dtype=np.float32)

        matrix = torch.tensor(matrix, dtype=torch.float32)
        matrix = matrix.unsqueeze(0)
        label = torch.tensor(label, dtype=torch.long)

        return matrix, label


# =========================
# 3. CNN模型定义
# =========================


class FaultCNN(nn.Module):
    def __init__(self, num_classes: int = 4):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(128, num_classes),
        )

        self._initialize_weights()

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.constant_(m.bias, 0)


# =========================
# 4. 训练与测试函数
# =========================


def train_one_epoch(model, dataloader, criterion, optimizer):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in dataloader:
        inputs = inputs.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, dim=1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    return running_loss / total, correct / total


def evaluate(model, dataloader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

    return running_loss / total, correct / total, all_labels, all_preds


# =========================
# 5. 混淆矩阵
# =========================


def compute_confusion_matrix(labels, preds, num_classes: int = 4):
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    for true_label, pred_label in zip(labels, preds):
        matrix[int(true_label)][int(pred_label)] += 1
    return matrix


def print_confusion_matrix(matrix, title: str) -> None:
    print(f"\n{title}")
    print("行表示真实类别，列表示预测类别\n")
    header = ["真实\\预测"] + [LABEL_TO_CLASS[i] for i in range(NUM_CLASSES)]
    print("{:<10s}".format(header[0]), end="")
    for h in header[1:]:
        print("{:<10s}".format(h), end="")
    print()
    for i in range(NUM_CLASSES):
        print("{:<10s}".format(LABEL_TO_CLASS[i]), end="")
        for j in range(NUM_CLASSES):
            print("{:<10d}".format(matrix[i][j]), end="")
        print()


def _maybe_save_fold_curves(
    fold: int,
    train_acc_list: list,
    val_acc_list: list,
    train_loss_list: list,
    val_loss_list: list,
    out_dir: Path,
) -> None:
    if not HAS_MPL:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure()
    plt.plot(range(1, len(train_acc_list) + 1), train_acc_list, label="Train Accuracy")
    plt.plot(range(1, len(val_acc_list) + 1), val_acc_list, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(True)
    plt.savefig(out_dir / f"accuracy_curve_fold_{fold}.png", dpi=300)
    plt.close()

    plt.figure()
    plt.plot(range(1, len(train_loss_list) + 1), train_loss_list, label="Train Loss")
    plt.plot(range(1, len(val_loss_list) + 1), val_loss_list, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(out_dir / f"loss_curve_fold_{fold}.png", dpi=300)
    plt.close()


def _plot_phase1_summary(
    out_dir: Path,
    fold_acc_list: list[float],
    fold_loss_list: list[float],
    mean_acc: float,
    std_acc: float,
    test_acc: float,
    cv_cm: np.ndarray,
    te_cm: np.ndarray,
) -> None:
    """Phase1 summary figure: per-fold metrics + OOF / hold-out confusion matrices (English labels)."""
    if not HAS_MPL:
        print("未安装 matplotlib，跳过 Phase1 汇总图（可 pip install matplotlib）。")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    folds = np.arange(1, len(fold_acc_list) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))

    ax = axes[0, 0]
    ax.bar(folds, np.asarray(fold_acc_list) * 100.0, color="steelblue", edgecolor="black")
    ax.axhline(
        mean_acc * 100.0,
        color="crimson",
        linestyle="--",
        label=f"Mean {mean_acc * 100:.2f}%",
    )
    ax.set_xlabel("Fold")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title("5-fold CV: validation accuracy per fold")
    ax.set_xticks(folds)
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[0, 1]
    ax.bar(folds, fold_loss_list, color="darkseagreen", edgecolor="black")
    ax.set_xlabel("Fold")
    ax.set_ylabel("Validation loss")
    ax.set_title("5-fold CV: validation loss per fold")
    ax.set_xticks(folds)
    ax.grid(True, axis="y", alpha=0.3)

    class_names = list(CLASS_NAMES_EN)

    def _imshow_cm(ax_, cm: np.ndarray, title: str) -> None:
        im = ax_.imshow(cm, interpolation="nearest", cmap="Blues")
        ax_.set_title(title)
        ax_.set_xticks(range(NUM_CLASSES))
        ax_.set_yticks(range(NUM_CLASSES))
        ax_.set_xticklabels(class_names, rotation=35, ha="right", fontsize=8)
        ax_.set_yticklabels(class_names, fontsize=8)
        ax_.set_ylabel("True label")
        ax_.set_xlabel("Predicted label")
        plt.colorbar(im, ax=ax_, fraction=0.046)
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                ax_.text(j, i, str(int(cm[i, j])), ha="center", va="center", color="black", fontsize=9)

    _imshow_cm(
        axes[1, 0],
        cv_cm,
        "OOF confusion (train pool, val-fold predictions)",
    )
    _imshow_cm(
        axes[1, 1],
        te_cm,
        f"Hold-out test confusion (acc={test_acc * 100:.2f}%)",
    )

    fig.suptitle(
        f"Phase1 summary | CV val acc: {mean_acc * 100:.2f}% +/- {std_acc * 100:.2f}%",
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    path = out_dir / "phase1_summary.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 Phase1 汇总图: {path}")


def _save_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入 JSON: {path}")


def train_with_early_stopping(
    dataset: STFTMatrixDataset,
    train_abs: np.ndarray,
    val_abs: np.ndarray,
    *,
    fold: int | None,
    k_folds: int | None,
    log_prefix: str = "",
) -> dict:
    """
    同一套优化器/早停逻辑。返回 best_state（CPU）、OOF 用预测、以及达到最佳验证准确率时的 epoch（1-based）。
    """
    if fold is not None and k_folds is not None:
        prefix = f"Fold [{fold}/{k_folds}]"
    else:
        prefix = log_prefix or "Train"

    train_subset = Subset(dataset, train_abs)
    val_subset = Subset(dataset, val_abs)
    train_loader = DataLoader(train_subset, batch_size=TRAIN_BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=TEST_BATCH_SIZE, shuffle=False)

    model = FaultCNN(num_classes=NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )

    best_val_acc = 0.0
    best_val_loss = float("inf")
    best_model_state: dict | None = None
    best_epoch_1based = 1
    patience = 10
    no_improve_epochs = 0

    train_acc_list: list[float] = []
    val_acc_list: list[float] = []
    train_loss_list: list[float] = []
    val_loss_list: list[float] = []

    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion)

        train_acc_list.append(train_acc)
        val_acc_list.append(val_acc)
        train_loss_list.append(train_loss)
        val_loss_list.append(val_loss)

        print(
            f"{prefix} Epoch [{epoch + 1:02d}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc * 100:.2f}%"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch_1based = epoch + 1
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        if no_improve_epochs >= patience:
            print(f"{prefix}：验证集准确率连续 {patience} 轮未提升，提前停止。")
            break

    assert best_model_state is not None
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_model_state.items()})
    final_val_loss, final_val_acc, final_labels, final_preds = evaluate(
        model, val_loader, criterion
    )

    return {
        "best_model_state": best_model_state,
        "best_val_acc": float(best_val_acc),
        "best_val_loss": float(best_val_loss),
        "best_epoch_1based": int(best_epoch_1based),
        "epochs_ran": len(train_acc_list),
        "final_val_acc": float(final_val_acc),
        "final_val_loss": float(final_val_loss),
        "final_labels": final_labels,
        "final_preds": final_preds,
        "train_acc_list": train_acc_list,
        "val_acc_list": val_acc_list,
        "train_loss_list": train_loss_list,
        "val_loss_list": val_loss_list,
    }


# =========================
# 6. 主程序：分组留出测试集 + 训练子集 StratifiedGroupKFold + 独立测试一次
# =========================


def main() -> None:
    ap = argparse.ArgumentParser(description="放电 CNN：分组留出 + CV；可选仅 Phase1。")
    ap.add_argument(
        "--phase1-only",
        action="store_true",
        help="只跑 Phase1（CV + 选出最佳折 + 留出测 + JSON/CSV/图），跳过 Phase2。",
    )
    args = ap.parse_args()

    set_seed(SEED)
    print(f"当前设备: {DEVICE}")
    project_dir = Path(__file__).resolve().parent

    root = Path(DATA_ROOT)
    if not root.is_dir():
        alt = Path(__file__).resolve().parent / "dataset"
        if alt.is_dir():
            root = alt
        else:
            raise FileNotFoundError(f"数据根目录不存在: {DATA_ROOT} 或 {alt}")

    dataset = STFTMatrixDataset(root)
    labels = np.array(dataset.labels, dtype=int)
    groups = np.array([sample_group_id(p) for p in dataset.samples])

    print(f"数据根目录: {root}")
    print(f"总样本数: {len(dataset)}")

    train_idx, test_idx = stratified_group_train_test_indices(
        labels, groups, test_size=HELD_OUT_TEST_SIZE, random_state=SEED
    )
    print(
        f"分组留出：训练池样本数={len(train_idx)}，独立测试集样本数={len(test_idx)} "
        f"(test_size={HELD_OUT_TEST_SIZE}，按分组分层)"
    )

    test_loader = DataLoader(
        Subset(dataset, test_idx),
        batch_size=TEST_BATCH_SIZE,
        shuffle=False,
    )

    y_tr = labels[train_idx]
    g_tr = groups[train_idx]
    n_tr = len(train_idx)
    X_dummy = np.zeros(n_tr)

    k_folds = 5
    sgkf = StratifiedGroupKFold(n_splits=k_folds, shuffle=True, random_state=SEED)

    fold_acc_list: list[float] = []
    fold_loss_list: list[float] = []
    all_cv_labels: list = []
    all_cv_preds: list = []

    best_overall_val_acc = -1.0
    best_overall_fold = -1
    best_overall_state: dict | None = None

    for fold, (tr_rel, va_rel) in enumerate(
        sgkf.split(X_dummy, y_tr, g_tr),
        start=1,
    ):
        train_abs = train_idx[tr_rel]
        val_abs = train_idx[va_rel]

        print("\n" + "=" * 60)
        print(f"第 {fold}/{k_folds} 折（仅在训练池内；验证折与训练折分组互不重叠）")
        print("=" * 60)

        print(f"本折训练样本数: {len(train_abs)}，验证样本数: {len(val_abs)}")

        out_fold = train_with_early_stopping(
            dataset,
            train_abs,
            val_abs,
            fold=fold,
            k_folds=k_folds,
        )
        final_val_loss = out_fold["final_val_loss"]
        final_val_acc = out_fold["final_val_acc"]
        final_labels = out_fold["final_labels"]
        final_preds = out_fold["final_preds"]
        train_acc_list = out_fold["train_acc_list"]
        val_acc_list = out_fold["val_acc_list"]
        train_loss_list = out_fold["train_loss_list"]
        val_loss_list = out_fold["val_loss_list"]

        model = FaultCNN(num_classes=NUM_CLASSES).to(DEVICE)
        model.load_state_dict(
            {k: v.to(DEVICE) for k, v in out_fold["best_model_state"].items()}
        )
        fold_acc_list.append(final_val_acc)
        fold_loss_list.append(final_val_loss)
        all_cv_labels.extend(final_labels)
        all_cv_preds.extend(final_preds)

        print(f"\n第 {fold} 折最佳验证集准确率: {final_val_acc * 100:.2f}%")
        print(f"第 {fold} 折最佳验证集损失: {final_val_loss:.4f}")

        fold_ckpt = project_dir / f"best_cnn_model_fold_{fold}.pth"
        torch.save(model.state_dict(), fold_ckpt)
        print(f"第 {fold} 折权重已保存: {fold_ckpt}")

        if final_val_acc > best_overall_val_acc:
            best_overall_val_acc = final_val_acc
            best_overall_fold = fold
            best_overall_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        _maybe_save_fold_curves(
            fold, train_acc_list, val_acc_list, train_loss_list, val_loss_list, project_dir
        )

    assert best_overall_state is not None
    final_ckpt = project_dir / "best_cnn_model.pth"
    torch.save(best_overall_state, final_ckpt)
    print(
        f"\nCV 中选定的最佳折: 第 {best_overall_fold} 折（验证准确率 {best_overall_val_acc * 100:.2f}%），"
        f"已写入 {final_ckpt}（与后续 load 一致）"
    )

    mean_acc = float(np.mean(fold_acc_list))
    std_acc = float(np.std(fold_acc_list))
    mean_loss = float(np.mean(fold_loss_list))
    std_loss = float(np.std(fold_loss_list))

    print("\n" + "=" * 60)
    print("训练池上 5 折 StratifiedGroupKFold 汇总")
    print("=" * 60)
    for i, acc in enumerate(fold_acc_list, start=1):
        print(f"第 {i} 折验证集准确率: {acc * 100:.2f}%")
    print(f"\n平均验证集准确率: {mean_acc * 100:.2f}% ± {std_acc * 100:.2f}%")
    print(f"平均验证集损失: {mean_loss:.4f} ± {std_loss:.4f}")

    cv_cm = compute_confusion_matrix(all_cv_labels, all_cv_preds, num_classes=NUM_CLASSES)
    print_confusion_matrix(cv_cm, title="训练池 5 折 OOF 汇总混淆矩阵（验证折预测拼接）")
    cv_cm_path = project_dir / "cv_confusion_matrix.csv"
    np.savetxt(cv_cm_path, cv_cm, delimiter=",", fmt="%d")

    fold_results = np.array([[i + 1, fold_acc_list[i], fold_loss_list[i]] for i in range(k_folds)])
    cv_results_path = project_dir / "cv_results.csv"
    np.savetxt(
        cv_results_path,
        fold_results,
        delimiter=",",
        fmt="%.6f",
        header="fold,accuracy,loss",
        comments="",
    )
    print(f"\n已保存: {cv_cm_path.name}, {cv_results_path.name}")

    # ---------- 独立测试集：仅评估一次 ----------
    print("\n" + "=" * 60)
    print("独立测试集评估（权重来自 CV 最佳折，见 best_cnn_model.pth）")
    print("=" * 60)

    model_final = FaultCNN(num_classes=NUM_CLASSES).to(DEVICE)
    model_final.load_state_dict(torch.load(final_ckpt, map_location=DEVICE, weights_only=True))
    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc, test_labels, test_preds = evaluate(model_final, test_loader, criterion)

    print(f"\n独立测试集 Loss: {test_loss:.4f}")
    print(f"独立测试集 Accuracy: {test_acc * 100:.2f}%")

    te_cm = compute_confusion_matrix(test_labels, test_preds, num_classes=NUM_CLASSES)
    print_confusion_matrix(te_cm, title="独立测试集混淆矩阵")
    holdout_cm_path = project_dir / "confusion_matrix_test_holdout.csv"
    np.savetxt(holdout_cm_path, te_cm, delimiter=",", fmt="%d")
    print(f"已保存: {holdout_cm_path.name}")

    record_phase1: dict = {
        "written_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "phase1_cv_best_fold",
        "config": {
            "DATA_ROOT": str(root),
            "SEED": SEED,
            "HELD_OUT_TEST_SIZE": HELD_OUT_TEST_SIZE,
            "INNER_ES_GROUP_TEST_SIZE": INNER_ES_GROUP_TEST_SIZE,
            "INNER_ES_SPLIT_SEED": INNER_ES_SPLIT_SEED,
            "EPOCHS": EPOCHS,
            "LEARNING_RATE": LEARNING_RATE,
            "k_folds": k_folds,
        },
        "n_total": int(len(dataset)),
        "n_train_pool": int(len(train_idx)),
        "n_test_holdout": int(len(test_idx)),
        "cv_best_fold": int(best_overall_fold),
        "cv_best_fold_val_accuracy": round(float(best_overall_val_acc), 6),
        "cv_mean_val_accuracy": round(mean_acc, 6),
        "cv_std_val_accuracy": round(std_acc, 6),
        "cv_per_fold": [
            {
                "fold": i + 1,
                "val_accuracy": round(float(fold_acc_list[i]), 6),
                "val_loss": round(float(fold_loss_list[i]), 6),
            }
            for i in range(k_folds)
        ],
        "oof_confusion_matrix": cv_cm.tolist(),
        "holdout_test_metrics": {
            "weights_file": str(final_ckpt.name),
            "weights_path": str(final_ckpt),
            "loss": round(float(test_loss), 6),
            "accuracy": round(float(test_acc), 6),
            "confusion_matrix": te_cm.tolist(),
        },
        "artifacts_dir": str(project_dir),
        "phase1_only_run": bool(args.phase1_only),
    }
    phase1_json = project_dir / "cnn_run_record_phase1_cv_best.json"
    _save_json(phase1_json, record_phase1)

    _plot_phase1_summary(
        project_dir,
        fold_acc_list,
        fold_loss_list,
        mean_acc,
        std_acc,
        float(test_acc),
        cv_cm,
        te_cm,
    )

    if args.phase1_only:
        print("\n已按 --phase1-only 结束，未运行 Phase2。")
        return

    # ---------- Phase 2：监控集早停定轮数 → 全训练池重训 → 再测留出集 ----------
    print("\n" + "=" * 60)
    print(
        "Phase 2：训练池内按分组再划分监控集（早停）→ 用 best_epoch 在「全训练池」上重训"
        " → 同一独立测试集再评估"
    )
    print("=" * 60)

    fit_rel, es_rel = stratified_group_train_test_indices(
        labels[train_idx],
        groups[train_idx],
        test_size=INNER_ES_GROUP_TEST_SIZE,
        random_state=INNER_ES_SPLIT_SEED,
    )
    fit_abs = train_idx[fit_rel]
    es_abs = train_idx[es_rel]
    print(
        f"内层划分（种子={INNER_ES_SPLIT_SEED}）：拟合子集样本={len(fit_abs)}，"
        f"早停监控集样本={len(es_abs)}（均来自训练池，与留出测试无关）"
    )

    out_inner = train_with_early_stopping(
        dataset,
        fit_abs,
        es_abs,
        fold=None,
        k_folds=None,
        log_prefix="Phase2-inner",
    )
    best_ep = max(1, int(out_inner["best_epoch_1based"]))
    print(
        f"\n内层早停：最佳验证准确率 {out_inner['best_val_acc'] * 100:.2f}% "
        f"（epoch={best_ep}），将在全训练池上训练 {best_ep} 个 epoch。"
    )

    set_seed(SEED)
    model_full = FaultCNN(num_classes=NUM_CLASSES).to(DEVICE)
    crit_ft = nn.CrossEntropyLoss()
    opt_ft = torch.optim.Adam(
        model_full.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4,
    )
    full_train_loader = DataLoader(
        Subset(dataset, train_idx),
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=True,
    )
    for ep in range(best_ep):
        tr_loss, tr_acc = train_one_epoch(model_full, full_train_loader, crit_ft, opt_ft)
        print(
            f"Phase2-full Epoch [{ep + 1:02d}/{best_ep}] "
            f"Train Loss: {tr_loss:.4f}, Train Acc: {tr_acc * 100:.2f}%（全训练池）"
        )

    full_ckpt = project_dir / "best_cnn_model_fulltrain.pth"
    torch.save(model_full.state_dict(), full_ckpt)
    print(f"\n全训练池模型已保存: {full_ckpt}")

    test_loss_ft, test_acc_ft, test_labels_ft, test_preds_ft = evaluate(
        model_full, test_loader, crit_ft
    )
    print(f"\nPhase2 独立测试集 Loss: {test_loss_ft:.4f}")
    print(f"Phase2 独立测试集 Accuracy: {test_acc_ft * 100:.2f}%")
    te_cm_ft = compute_confusion_matrix(test_labels_ft, test_preds_ft, num_classes=NUM_CLASSES)
    print_confusion_matrix(te_cm_ft, title="Phase2 独立测试集混淆矩阵（全训练池重训）")
    cm_ft_path = project_dir / "confusion_matrix_test_holdout_fulltrain.csv"
    np.savetxt(cm_ft_path, te_cm_ft, delimiter=",", fmt="%d")
    print(f"已保存: {cm_ft_path}")

    record_phase2: dict = {
        "written_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "phase2_full_train_pool_then_holdout",
        "config": record_phase1["config"],
        "inner_split": {
            "n_fit": int(len(fit_abs)),
            "n_monitor": int(len(es_abs)),
            "INNER_ES_GROUP_TEST_SIZE": INNER_ES_GROUP_TEST_SIZE,
            "INNER_ES_SPLIT_SEED": INNER_ES_SPLIT_SEED,
        },
        "inner_early_stop": {
            "best_val_accuracy": round(float(out_inner["best_val_acc"]), 6),
            "best_val_loss": round(float(out_inner["best_val_loss"]), 6),
            "best_epoch_1based": int(out_inner["best_epoch_1based"]),
            "epochs_ran_inner": int(out_inner["epochs_ran"]),
        },
        "full_train": {
            "n_samples": int(len(train_idx)),
            "epochs_trained": best_ep,
            "weights_file": str(full_ckpt.name),
        },
        "holdout_test_metrics": {
            "loss": round(float(test_loss_ft), 6),
            "accuracy": round(float(test_acc_ft), 6),
            "confusion_matrix": te_cm_ft.tolist(),
        },
        "comparison_phase1_holdout_accuracy": round(float(test_acc), 6),
    }
    _save_json(project_dir / "cnn_run_record_phase2_full_train.json", record_phase2)


if __name__ == "__main__":
    main()
