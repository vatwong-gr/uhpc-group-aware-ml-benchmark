# RPC-ML-2026

**Machine Learning Prediction of the Mechanical Properties of Fly Ash
Reactive Powder Concrete: A Leakage-Safe Multi-Algorithm Benchmark with
Conformal Uncertainty Quantification** (Paper P_ML01)

Dhruv Melwani (KUCSC) · Krit Chaimoon (MSU) · Kittisak Lathong (MSU) ·
Vatwong Greepala (KUCSC, corresponding)

---

## What this project does (in one paragraph)

Reactive Powder Concrete (RPC) is an ultra-high-strength concrete. Measuring
its strength means physically casting and crushing specimens in a lab — slow
and expensive. This project trains machine-learning models that **predict**
the strength of a concrete mix from its recipe (how much cement, water, fly
ash, silica fume, steel fibre, etc.), so a promising mix can be screened
before anyone mixes it. Crucially, it does this **honestly**: it avoids the
subtle data-leakage that inflates accuracy in much of the published
literature, and every prediction comes with a **calibrated uncertainty
interval** ("128 MPa, and we are 90% confident the true value is
118-138 MPa") rather than a bare number.

Two properties are predicted, as two independent models:
- **fc** — compressive strength
- **ff** — flexural strength

---

## Why "leakage-safe" matters (the core idea)

One concrete recipe is often tested several times (different ages, specimen
sizes). Those rows all describe the **same mixture**. If you split data into
train/test randomly, rows from the same mixture can land on both sides, and
the model effectively "sees the answer" during testing — accuracy looks great
but is fake. We prevent this by splitting **by mixture** (GroupKFold), so
every row of a mixture stays entirely in train or entirely in test.

To *prove* this matters, the pipeline runs the benchmark twice: the correct
grouped way, and the naive random way. The gap between them — the **optimism
gap** — is a flagship result of the paper (random splitting inflates R2 by up
to ~0.13 on this data).

---

## Headline results (full tuned run)

| Target | Best model | R2 (honest, GroupKFold) |
|---|---|---|
| fc (compressive) | CatBoost | 0.91 |
| ff (flexural) | Stacking ensemble | 0.81 |

**Uncertainty intervals** hold their 90% guarantee **in-domain** (cross-
validation coverage 92.7% / 91.8%; real MSU lab data 90.9%) and measurably
**under-cover on external literature datasets** (Marani 70.5%, Malik 57.0%) —
a genuine, reported distribution-shift finding, not a bug.

---

## Repository layout

```
RPC-ML-2026/
├── run.py                     # main entry point — runs the whole pipeline
├── sanity_checks.py           # independent leakage/coverage audit (run before every push)
├── config.yaml                # all protocol constants (seed, folds, alpha, calibration)
├── requirements.txt           # exact package versions (pinned, reproducible)
├── DATA_SOURCES.md            # SHA-256 hashes of every raw data file (integrity check)
│
├── data/
│   └── raw/                   # the input .xlsx files — NEVER committed, immutable
│
├── scripts/
│   ├── verify_data.py         # SHA-256 check: refuses to run on a modified data file
│   ├── data_prep.py           # load sheets, drop flagged rows, build mixture groups, feature sets
│   ├── models.py              # the 10 algorithms + hyperparameter search spaces
│   ├── evaluate.py            # GroupKFold benchmark, nested tuning, random arm, per-fold metrics
│   ├── conformal.py           # split-conformal prediction intervals (+ Mondrian by fly-ash band)
│   ├── predict_tiers.py       # refit best model, predict + intervals across all test tiers
│   ├── visualize.py           # generates all 19 figures (vector PDF) from the run CSVs
│   ├── make_figure.py         # regenerate any single figure by name (per-figure CLI)
│   ├── shap_analysis.py       # SHAP feature-importance (which inputs drive predictions)
│   ├── sensitivity_mor.py     # MOR-55 vs full-301 flexural sensitivity (-> sensitivity_mor55.csv)
│   └── build_excel_summary.py # simplified, formula-linked results workbook
│
└── runs/                      # one self-contained, timestamped folder per run (the results record)
    └── <date>_<targets>/
        ├── cv_metrics.csv            # per-fold R2/RMSE/MAE, every algorithm
        ├── cv_summary.csv            # leaderboard: mean +/- SD across folds
        ├── fold_assignments.csv      # which mixture went in which fold (audit trail)
        ├── predictions_intervals.csv # per-row predictions + 90% intervals, all tiers
        ├── coverage_summary.csv      # empirical coverage per tier
        ├── feature_importance_*.csv  # SHAP values (quoted directly in the manuscript)
        ├── sensitivity_mor55.csv      # MOR-55 vs full-301 flexural sensitivity
        ├── environment.txt           # pip freeze + seed (reproducibility snapshot)
        ├── run_config.json           # exact settings + input file hashes + git commit
        ├── results_summary.xlsx      # human-readable summary workbook (cached values)
        └── figures/                  # all figures as vector PDF (see "Figures" below)
```

---

## Figures

All figures are **vector PDF** (journal requirement) using the **Okabe-Ito**
colour-blind-safe palette (one central palette in `visualize.py`; swap one
block if a house style is supplied). Every figure is generated from the
committed run CSVs, so it is reproducible from the run folder alone.

| Figure | What it shows |
|---|---|
| leaderboard_{fc,ff} | ranked R2 with error bars (GroupKFold) |
| optimism_gap_{fc,ff} | dumbbell: honest vs leaky R2 (flagship) |
| size_ablation_{fc,ff} | full vs no-size features (leakage check) |
| parity_fc / parity_fs_ff | 3-panel parity (CV / external / Tier C) with stats box, +/-10% envelope, filled/hollow markers |
| coverage_{fc,ff} | empirical coverage per tier vs 90% target |
| interval_width_{fc,ff} | interval-width distribution per tier |
| intervals_{fc,ff} | sorted predictions with conformal band + coverage/width |
| msu_{fc,ff} | 11 MSU anchors with interval whiskers, in-domain vs RPC-CA |
| ood_ff | interval width in- vs out-of-distribution (Tier B-FS) |
| shap_2panel | (a) fc and (b) ff feature importance, one figure |
| sens_mor_ff | MOR-55 vs full-301 flexural sensitivity (Suppl. S5) |

Regenerate all figures: `python scripts/visualize.py runs/<folder>`
Regenerate one figure:   `python scripts/make_figure.py runs/<folder> <name>`

## The 10 algorithms

Simple to complex: **Ridge**, **Elastic Net** (linear baselines), **SVR**
(kernel), **Random Forest**, **Extra Trees** (tree ensembles), **XGBoost**,
**LightGBM**, **CatBoost** (gradient boosting), **MLP** (small neural net),
and a **Stacking ensemble** (XGB + LightGBM + CatBoost + RF combined by an
elastic-net meta-learner, trained on out-of-fold predictions only).

---

## The evaluation tiers

| Tier | Data | What it answers |
|---|---|---|
| **CV (in-domain)** | Held-out folds of the training data | Does the model work on data like its training set? |
| **Tier B** | Marani-651 (different literature dataset, fc only) | Does it transfer to another compilation? |
| **Tier B-FS** | Malik-301 (external flexural, ff only; 66 OOD rows kept separate) | Does flexural transfer hold? |
| **Tier C** | 11 real KUCSC-MSU lab mixes | Does it work on brand-new physical experiments? |

---

## How to run it

### One-time setup
```bash
conda activate rpc_ml_2026
pip install -r requirements.txt
```
Place the raw data files in `data/raw/` (they are gitignored and must match
the hashes in `DATA_SOURCES.md`).

### Run the pipeline
```bash
# Full tuned run with everything (the main deliverable):
python run.py --target both --tune --random-arm --size-ablation --conformal

# Faster baseline (no tuning), single target:
python run.py --target fc
```
Flags: `--tune` (nested hyperparameter tuning), `--random-arm` (adds the naive
split for the optimism gap), `--size-ablation` (with/without specimen-size
features), `--conformal` (adds prediction intervals, then auto-generates SHAP, the MOR sensitivity CSV, all vector-PDF figures, and the cached-value Excel).

Every run creates a new `runs/<timestamp>_<targets>/` folder — nothing is ever
overwritten.

### Audit the run (always do this before committing)
```bash
python sanity_checks.py --data data/raw/Mahjoubi2021_V1_labeled.xlsx \
    --folds runs/<folder>/fold_assignments.csv \
    --metrics runs/<folder>/cv_metrics.csv \
    --intervals runs/<folder>/predictions_intervals.csv
```
This independently re-checks for leakage and coverage. In-domain tiers (CV,
Tier C) are held to a strict 90% coverage window; external tiers are reported
as expected-outside-window (distribution shift).

---

## Design principles (why the code looks the way it does)

- **Reproducible.** Fixed random seed (42) -> identical results every run. Each
  run records its exact package versions, input-file hashes, and git commit.
- **Auditable.** Every headline number traces to a committed CSV in a run
  folder. Nothing is reported "on trust" — the sanity checker recomputes it.
- **Honest about failure.** If an algorithm fails, it writes an explicit
  FAILED row — never a silent gap. Not-yet-built steps write DNF rows.
- **Data is immutable.** Raw files are never edited or committed; all
  transformations happen in code at runtime.
- **Separation of concerns.** Each script does one job; `run.py` orchestrates.
  Adding an algorithm touches only `models.py`; changing the grouping rule
  touches only one function.

---

## Data integrity & governance

Raw data files are verified against `DATA_SOURCES.md` (SHA-256) before every
run and are never committed to the repository. The grouping rule (one group =
one unique mixture, by exact match on composition columns) is ratified in
`GROUPING_SPEC`. Assumptions (e.g. Malik flexural age = 28 days) are flagged
in the data, never applied silently.

---

## Status

- **M1** — real-data baseline benchmark [done]
- **M2** — 10 algorithms, nested tuning, random arm, size ablation [done]
- **M3** — split-conformal intervals across all tiers (Mondrian, finite-sample corrected) [done]
- **M4** — figures, SHAP, simplified Excel [done]

Target submission: 22 August 2026.
