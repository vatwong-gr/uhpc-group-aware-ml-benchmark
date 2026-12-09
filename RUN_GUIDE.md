# RUN_GUIDE.md — How to read a `runs/` folder

Every `python run.py` invocation creates one self-contained, auditable
folder: `runs/<timestamp>_<targets>/`. Nothing in it is ever overwritten by
later runs. Contents:

## cv_metrics.csv — the raw per-fold record
One row = one algorithm on one outer fold. Columns:
- `target` (fc/ff), `algorithm`, `split_mode` (group = group-aware GroupKFold;
  random = the deliberately naive arm), `size_config` (FULL/NO_SIZE),
  `outer_fold` (0–4)
- `status` — OK, or FAILED with the error message in `error`
  (failures are never silent; a FAILED row is an explicit result)
- `R2`, `RMSE`, `MAE` — computed on that fold's held-out test set only
  (never pooled across folds)
- `best_params` — filled when nested tuning is on

## cv_summary.csv — the leaderboard
Per (target × algorithm × split_mode × config): mean and **sample** standard
deviation (ddof=1) of each metric across the 5 outer folds, plus `n_failed`
so any failure surfaces in the summary too. Sorted by RMSE within target.
Reading example (illustrative values, not a result): `fc | LightGBM | group | R2_mean 0.910 | R2_sd 0.042`
means: across 5 grouped folds, LightGBM explained on average 91% of
strength variance, ±4.2 points fold-to-fold.

## fold_assignments.csv — the audit trail for grouping
One row per training record (group mode only): `target, row_id, group_id,
outer_fold`. This is what `sanity_checks.py` uses to independently verify
that no mixture family ever straddles train and test. fc = 613 rows / 198
groups; ff = 316 rows / 137 groups (the July 2026 runs and runs/r2_part5_5: fc 618 / 199).

## environment.txt — reproducibility snapshot
Exact package versions (`pip freeze`), Python version, and the global seed
(42). Anyone re-running with this environment and the verified input file
reproduces these numbers exactly.

## run_config.json — what this run actually did
Targets, tuning on/off, split arms, feature configs, the full config.yaml
contents, and the SHA-256 of every input file as loaded — the complete
"recipe" of the run.

## Verification workflow (after every run)
```
python sanity_checks.py --data data/raw/Mahjoubi2021_V1_labeled.xlsx \
    --folds runs/<folder>/fold_assignments.csv \
    --metrics runs/<folder>/cv_metrics.csv
```
Expected: ALL GREEN. A FAIL means stop — do not use the numbers of the run.

## Key facts about model state (common question)
Models have NO memory between runs. Every run constructs every model from
scratch, trains it inside its fold, uses it, and discards it. Re-running
cannot degrade (or improve) anything: with seed 42 fixed, re-running the
same command on the same data produces byte-identical results. Models only
persist if explicitly saved to disk (the pipeline saves no models).
