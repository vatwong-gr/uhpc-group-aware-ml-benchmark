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
<<<<<<< HEAD
| Compressive strength (fc) | Mahjoubi V1, fc sheet — 626 records, 8 flagged excluded to 618 | Tier B: Marani-651 (common-feature) · Tier C: 11 KUCSC-MSU mixes |
| Flexural strength (ff) | Mahjoubi V1, ff sheet — 317 records, 1 flagged excluded to 316 | Tier B-FS: screened Malik compilation · Tier C: 11 KUCSC-MSU mixes |
=======
| Compressive strength (fc) | Mahjoubi V1, fc sheet — 626 records, 8 flagged excluded → 618 | Tier B: Marani-651 (common-feature) · Tier C: 11 KUCSC–MSU mixes |
| Flexural strength (ff) | Mahjoubi V1, ff sheet — 317 records, 1 flagged excluded → 316 | Tier B: Malik Dataset · Tier C only: 11 KUCSC–MSU mixes|
>>>>>>> cf46424410c079d2cf611924e4f9fce6b37a8c20

Ten algorithms: Ridge, Elastic Net, SVR, RandomForest, Extra Trees, XGBoost,
LightGBM, CatBoost, MLP, and a stacking ensemble (XGB+LGBM+CatBoost+RF bases,
elastic-net meta-learner fitted on out-of-fold predictions only).

## Leakage-safe protocol

- GroupKFold cross-validation. **Group = mixture identity**, assigned by
  exact match on the 21 composition columns (GROUPING_SPEC, ratified). Same
  mixture at a different curing age or specimen size stays in one group;
  grouping is deterministic, never similarity-based, and the data file is
  never modified.
- Nested CV: inner loop tunes hyperparameters, outer loop estimates
  generalisation; preprocessing fitted inside training folds only.
- Parallel naive random split reported as the **optimism gap**.
- Tier B uses the 12-variable common-feature configuration (no imputation of
  columns Marani never measured).
- Size-feature ablation (FULL vs NO_SIZE) as a second, feature-level leakage
  check.
- Conformal prediction intervals (split conformal via MAPIE, Mondrian by
  fly-ash band, 90% nominal), calibrated independently per target.

## Data integrity

All input files are verified against `DATA_SOURCES.md` (SHA-256) before
loading — see `scripts/verify_data.py`. Raw data files are **immutable**:
never edit, never re-save; all transformations happen at pipeline runtime.
Raw data is never committed to this repository.

## Setup & run

```
conda activate rpc_ml_2026
pip install -r requirements.txt

python run.py --target both              # fc and ff, leakage-safe baseline
python run.py --target fc --random-arm   # add the naive arm (optimism gap)
python run.py --target both --tune --size-ablation   # M2: tuning + ablation
```

Each invocation writes a self-contained, timestamped folder
`runs/<timestamp>_<targets>/`:

| File | Contents |
|---|---|
| `cv_metrics.csv` | per-fold R2/RMSE/MAE, one row per algorithm x fold (FAILED rows explicit) |
| `cv_summary.csv` | leaderboard: mean +/- sample-SD (ddof=1) across folds |
| `fold_assignments.csv` | row_id to group_id to outer fold (audit trail) |
| `environment.txt` | pip freeze + seed (reproducibility snapshot) |
| `run_config.json` | exact settings + verified input hashes |

## Verification (run before every push)

```
python sanity_checks.py --data data/raw/Mahjoubi2021_V1_labeled.xlsx \
    --folds runs/<folder>/fold_assignments.csv \
    --metrics runs/<folder>/cv_metrics.csv
```
Expected: `RESULT: ALL GREEN`. A FAIL means do not push.

## Delivery milestones (IMPLEMENTATION_BRIEF)

- **M1** (done) real-data baseline benchmark (both targets), ratified
  grouping, sanity checks green, per-fold outputs
- **M2** all 10 algorithms incl. stacking, nested 5/3 CV, random arm, size
  ablation
- **M3** conformal intervals (split conformal, Mondrian FA bands, coverage)
- **M4** frozen Tier B / Tier C predictions + intervals; prediction tool

## Repository layout

```
DATA_SOURCES.md      file names + SHA-256 hashes (verification reference)
config.yaml          protocol constants (seed, folds, alpha, calibration)
requirements.txt     pinned environment
sanity_checks.py     pre-push leakage & integrity audit
data/raw/            input .xlsx files (gitignored, immutable)
scripts/             pipeline modules (verify_data, data_prep, models, evaluate)
runs/                one folder per run — the auditable results record
notebooks/           exploration only
papers/              manuscript-related material
run.py               entry point
```
