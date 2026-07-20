# RPC-ML-2026

Pipeline for **Paper 1 (P_ML01)**:

> **Machine Learning Prediction of the Mechanical Properties of Fly Ash
> Reactive Powder Concrete: A Leakage-Safe Multi-Algorithm Benchmark with
> Conformal Uncertainty Quantification**

Dhruv Melwani (KUCSC) · Krit Chaimoon (MSU) · Kittisak Lathong (MSU) ·
Vatwong Greepala (KUCSC, corresponding)

## Scope

Two independent single-target benchmarks (never pooled, never multi-output):

| Target | Training data | External evidence |
|---|---|---|
| Compressive strength (fc) | Mahjoubi V1, fc sheet — 626 records, 8 flagged excluded → 618 | Tier B: Marani-651 (common-feature) · Tier C: 11 KUCSC–MSU mixes |
| Flexural strength (ff) | Mahjoubi V1, ff sheet — 317 records, 1 flagged excluded → 316 | Tier C only: 11 KUCSC–MSU mixes (no external flexural compilation exists) |

Ten algorithms: Ridge, Elastic Net, SVR, RandomForest, Extra Trees, XGBoost,
LightGBM, CatBoost, MLP, and a stacking ensemble (XGB+LGBM+CatBoost+RF bases,
elastic-net meta-learner fitted on out-of-fold predictions only).

## Leakage-safe protocol

- GroupKFold cross-validation, **group = mixture identity + literature source**
- Nested CV: inner loop tunes hyperparameters, outer loop estimates
  generalisation; preprocessing fitted inside training folds only
- Parallel naive random split reported as the **optimism gap**
- Tier B uses the 12-variable common-feature configuration (no imputation of
  columns Marani never measured)
- Size-feature ablation (with/without specimen dimensions) as a second,
  feature-level leakage check
- Conformal prediction intervals (MAPIE, CQR, Mondrian by fly-ash band, 90%),
  calibrated independently per target

## Data integrity

All input files are verified against `DATA_SOURCES.md` (SHA-256) before
loading — see `scripts/verify_data.py`. Raw data files are **immutable**:
never edit, never re-save; all transformations happen at pipeline runtime.
Raw data is never committed to this repository.

## Setup & run

```
conda activate rpc_ml_2026
python run.py --target fc    # compressive-strength benchmark
python run.py --target ff    # flexural-strength benchmark
```

Outputs land in `runs/<date>_<target>/` as the six per-target files defined
by the Q12 checklist: `cv_summary.csv`, `cv_per_fold.csv`,
`test_predictions_intervals.csv`, `feature_importance.csv`,
`importance.png`, `report.json`, plus figure PNGs.

## Repository layout

```
DATA_SOURCES.md      file names + SHA-256 hashes (the verification reference)
data/raw/            input .xlsx files (gitignored, immutable)
scripts/             pipeline modules
runs/                one folder per run — the auditable results record
notebooks/           exploration only
papers/              manuscript-related material
run.py               entry point
```
