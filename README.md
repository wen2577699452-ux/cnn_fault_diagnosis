# CNN fault diagnosis (partial discharge)

Train a lightweight CNN on 64×64 STFT matrices for four PD fault classes (CRDC / SFDC / ITDC / FLDC).

## Setup

```bash
pip install torch numpy scikit-learn matplotlib
```

Place data under `Dataset/<CLASS>/` as in the repo (`.csv` / `.npy` / `.txt`).

## Run

```bash
python cnn.py              # Phase1 (CV + hold-out) then Phase2 (full-train retrain)
python cnn.py --phase1-only
```

Outputs (under this directory): checkpoints `best_cnn_model*.pth`, `cv_results.csv`, confusion matrices, `cnn_run_record_phase1_cv_best.json`, and `phase1_summary.png` (requires matplotlib).

## Method (brief)

1. Stratified **group** hold-out test set (default 20% of groups).
2. **StratifiedGroupKFold** on the training pool; per-fold early stopping; OOF metrics.
3. Best fold by validation accuracy → evaluate **once** on the hold-out set (Phase 1).
4. Optional Phase 2: inner monitor split for epoch budget → train on the full training pool → same hold-out test.
