# Group-Aware Machine Learning Benchmark for Mechanical Properties of Ultra-High-Performance Concrete with Conformal Uncertainty Quantification

This repository holds the analysis code and the archived run outputs of the article

> D. Melwani, K. Chaimoon, K. Lathong, V. Greepala, "Group-Aware Machine Learning Benchmark for Mechanical Properties of Ultra-High-Performance Concrete with Conformal Uncertainty Quantification", *Results in Engineering* (2026). DOI of the article: to be added.

Dhruv Melwani and Vatwong Greepala (corresponding author): Department of Civil and Environmental Engineering, Faculty of Science and Engineering, Kasetsart University Chalermphrakiat Sakon Nakhon Province Campus, Sakon Nakhon, Thailand. Krit Chaimoon and Kittisak Lathong: Structural Engineering Research Unit, Faculty of Engineering, Mahasarakham University, Maha Sarakham, Thailand.

Repository: https://github.com/vatwong-gr/uhpc-group-aware-ml-benchmark (branch `ml01-r2`).

The article benchmarks ten machine-learning algorithms for the compressive and flexural strength of ultra-high-performance concrete under cross-validation grouped by mixture, adds split-conformal 90% prediction intervals, and tests the frozen models on external literature data and on eleven new fly ash reactive powder concrete mixtures. All results are in the article and its Supplementary Material; this README does not repeat them.

## What the repository contains

| Path | Content |
|---|---|
| `run.py`, `config.yaml` | entry point and protocol constants of the first version of the pipeline |
| `scripts/` | the modules of the pipeline (`data_prep.py`, `models.py`, `evaluate.py`, `conformal.py`, `predict_tiers.py`, `visualize.py` and others) and one runner per run of the revised article (`run_r2_*.py`, `run_r3_*.py`) |
| `sanity_checks.py`, `scripts/verify_data.py` | independent checks of a run folder; SHA-256 check of the input files |
| `runs/` | one folder per run, with its per-fold metrics, per-record predictions, intervals, figures, `environment.txt` and `run_config.json` |
| `data/raw/tierC_targets_C6.csv` | the Tier C targets (see "The Tier C target file" below) |
| `DATA_SOURCES.md` | names and SHA-256 values of the input files |
| `RUN_GUIDE.md` | how to read a run folder |
| `docs/commit_map.tsv` | map of commit identifiers (see "Commit identifiers" below) |
| `docs/tabpfn_licence.txt` | licence text of TabPFN-3.5, as recorded for the TabPFN runs |
| `requirements.txt`, `requirements_b4_tabpfn.txt` | package versions |
| `LICENSE` | licence of the code |

Run folders:

| Folder | Runner | Content |
|---|---|---|
| `runs/r2_part4` | `scripts/run_r2_part4.py` | main run on the corrected data: ten algorithms, grouped and random splits, with and without the specimen-size inputs, both targets; grid-edge rule; conformal intervals; SHAP; figures |
| `runs/r2_part5_1` | `scripts/run_r2_part5_1.py` | grouped benchmark with two coarser group keys, all ten algorithms |
| `runs/r2_part5_2` | `scripts/run_r2_part5_2.py` | conformal intervals with XGBoost and ExtraTrees as base models, and with CatBoost at library defaults |
| `runs/r2_part5_2b` | `scripts/run_r2_part5_2b.py` | sensitivity of the conformal results to the calibration split, seeds 42 to 51, three base models |
| `runs/r2_part5_3` | `scripts/run_r2_part5_3.py` | in-domain cross-validation of the 12-variable model |
| `runs/r2_part5_4` | `scripts/run_r2_part5_4.py` | ten paired repeats of grouped and random cross-validation, seeds 42 to 51 |
| `runs/r2_part5_5` | `scripts/run_r2_part5_5.py` | grouped benchmark on the training database as published |
| `runs/r2_input_matrices` | `scripts/export_input_matrices_r2.py` | the 15 input matrices as the pipeline loaded them when they were exported, with `SHA256SUMS.txt` (see "What was removed from the history") |
| `runs/r2_6f_shared_predictions`, `runs/r2_6g_loader_units` | `scripts/r2_6f_shared_predictions.py`, `scripts/r2_loader_ranges.py` | two checks of the external flexural set and of the input ranges of each loader |
| `runs/r3_b2_mlp` | `scripts/run_r3_b2_mlp.py` | MLP with the extended grid of the regularisation parameter, in the repeated benchmark |
| `runs/r3_b3_normalised_nj1` | `scripts/run_r3_b3_normalised.py` | normalised-score split-conformal intervals, every ExtraTrees estimator on one thread (the run cited in the article); `runs/r3_b3_normalised` is the run of the same step made before that setting |
| `runs/r3_b4_tabpfn`, `runs/r3_b4_tabpfn_repeat42` | `scripts/run_r3_b4_tabpfn.py` | TabPFN as an additional baseline in the repeated benchmark; repeat of seed 42 |
| `runs/r3_b5_cqr` | `scripts/run_r3_b5_cqr.py` | conformalised quantile regression |
| `runs/revision_*` (four folders) | `scripts/revision_*.py` | analyses of the first revision round: coarser grouping keys, correlation of the inputs, conformal intervals with a tuned base model, reproducibility report |
| `runs/2026-07-20_073950_fc-ff` to `runs/2026-07-31_142807_fc-ff` (ten folders) | `run.py` | runs of the first version of the pipeline (July 2026), made before the data corrections of the revision; kept for the record |

Not in the repository:

- the four Excel workbooks that the pipeline reads (see "How to run");
- the scripts that computed some summary figures of the article from these run outputs (the confidence intervals of the optimism gap, the medians and ranges over the thirty conformal runs, the coverage by fly-ash group) and the scripts that screened the public datasets into the input workbooks.

## How to run

**Environment.** Python 3.12. `pip install -r requirements.txt`. Every run folder records the exact versions it ran with in `environment.txt`. The TabPFN runs used a separate environment (`requirements_b4_tabpfn.txt`); the TabPFN-3.5 weights are obtained through the `tabpfn` package under their own licence, are identified by SHA-256 in `runs/r3_b4_tabpfn/run_config.json`, and are not in this repository. The conformalised quantile regression run also needs the package `quantile-forest` (version in `runs/r3_b5_cqr/environment.txt`).

**Input files.** The pipeline reads its inputs from `data/raw/` and stops if a file does not match the SHA-256 recorded for it (`DATA_SOURCES.md`, `scripts/verify_data.py`, `scripts/data_prep.py`). Of these inputs only `data/raw/tierC_targets_C6.csv` is distributed here. The four Excel workbooks named in `DATA_SOURCES.md` are not in this repository: they were prepared from the public datasets listed below and from the experimental programme of the article, by the screening described in Section 2 of the article and in Sections S2 and S3 of its Supplementary Material. The input matrices as the pipeline loaded them are archived in `runs/r2_input_matrices/`.

**Commands.** Each runner gives its command in its module docstring. With the input files in place:

```bash
# first version of the pipeline (the July 2026 folders)
python run.py --target both --tune --random-arm --size-ablation --conformal

# runs of the revised article
python -m scripts.run_r2_part4 --out runs/r2_part4
python -m scripts.run_r2_part5_1 --out runs/r2_part5_1
python -m scripts.run_r2_part5_2 --out runs/r2_part5_2
python -m scripts.run_r2_part5_2b --out runs/r2_part5_2b
python -m scripts.run_r2_part5_3 --out runs/r2_part5_3
python -m scripts.run_r2_part5_4 --out runs/r2_part5_4
python -m scripts.run_r2_part5_5 --as-published --out runs/r2_part5_5
python -m scripts.run_r3_b2_mlp --out runs/r3_b2_mlp
python -m scripts.run_r3_b3_normalised --out runs/r3_b3_normalised_nj1
python -m scripts.run_r3_b4_tabpfn --out runs/r3_b4_tabpfn --licence docs/tabpfn_licence.txt
python -m scripts.run_r3_b5_cqr --out runs/r3_b5_cqr
```

Give a new `--out` folder to keep the archived outputs as they are.

**Reading and checking a run folder.** `RUN_GUIDE.md` explains every file of a run folder. `sanity_checks.py` re-checks a run from its own files:

```bash
python sanity_checks.py --data data/raw/Mahjoubi2021_V1_labeled.xlsx \
    --folds runs/<folder>/fold_assignments.csv \
    --metrics runs/<folder>/cv_metrics.csv
```

## Fixed settings of the models

The article gives the tuned ranges. The settings below are fixed in `scripts/models.py` and are not tuned.

| Model | Fixed settings |
|---|---|
| Ridge | library defaults |
| Elastic Net | `max_iter=20000` |
| SVR | RBF kernel; target standardised inside the pipeline |
| MLP | `max_iter=4000`, `early_stopping=True`; target standardised inside the pipeline |
| Random Forest, Extra Trees | 400 trees |
| XGBoost | 500 trees; 4 threads (`n_jobs=4`) |
| LightGBM | 500 trees |
| CatBoost | 500 iterations |
| Stacking ensemble | base learners XGBoost, LightGBM and CatBoost with 300 trees (iterations), depth 5 and learning rate 0.05, and Random Forest with 300 trees; elastic-net meta-learner with `max_iter=20000` |
| Preprocessing, all models | the three cement descriptors are one-hot encoded; the numeric inputs are standardised for Ridge, Elastic Net, SVR and MLP only; no imputation |

The grids that were run are recorded as `final_grids` in `runs/r2_part4/run_config.json`; `runs/r3_b2_mlp/run_config.json` records the extended grid of the MLP regularisation parameter.

## Data sources

Reference numbers in square brackets are those of the article.

| Role in the article | Source |
|---|---|
| Training database (compressive and flexural strength) | S. Mahjoubi, Y. Bao, "The key material properties of ultra-high-performance concrete (UHPC)", Mendeley Data, version 2 (2022), doi:10.17632/dd62d5hyzr.2 [27] |
| External compressive test set (Tier B) | A. Marani, A. Jamali, M. L. Nehdi, 810-record set, in the copy deposited on Mendeley Data by Kashem, Karim, Malo and Das, version 1 (2023), doi:10.17632/85r7bh4zsz.1 [29] |
| External flexural test set (Tier B-FS) | U. J. Malik, C. K. Lee, D. Mohotti, H. Mo, "Global dataset of UHPC mix designs with supplementary cementitious materials, nano additives, and sustainable fillers", Mendeley Data, version 2 (2025), doi:10.17632/czb7ww5pkz.2 [35] |
| Eleven experimental mixtures (Tier C) | the experimental programme of the article: mixture proportions and mean 28-day strengths in Table 3, specimen-level results in Supplementary Table S15 |

The three public datasets are available on Mendeley Data under CC BY 4.0 licences, as stated in the Data availability statement of the article. The data files of this repository keep the licences of their sources. This applies to the files that hold records of these datasets: the input matrices in `runs/r2_input_matrices/` and the per-record prediction files of the run folders.

The files in `runs/r3_b4_tabpfn` and `runs/r3_b4_tabpfn_repeat42` are outputs of TabPFN-3.5. They are subject to the TabPFN-3.5 License v1.0 (`docs/tabpfn_licence.txt`), which allows non-commercial use only.

## The Tier C target file

`data/raw/tierC_targets_C6.csv` gives the 28-day strengths of the eleven experimental mixtures. The specimen-level results of M010 and M011, and their standard deviations and coefficients of variation, are not included: they belong to a separate project at the testing laboratory and are available from the corresponding author on reasonable request with the permission of that project. Their means are included, and the pipeline reads only the column `mean_mpa_C6`.

The run records of `runs/r2_part4`, `r2_part5_2`, `r2_part5_2b` and `r2_part5_3` carry the SHA-256 of the full target file used at run time. The published file differs from it in the specimen-level, standard-deviation and coefficient-of-variation cells of M010 and M011, which are empty, and in three columns that the pipeline does not read and that are not included; that hash therefore does not match the published file, while every Tier C target is the same.

## What was removed from the history

In the files of the first version of the pipeline the Tier C targets were not yet the published means. These files are the July 2026 run folders, `runs/revision_task4_conformal_tuned`, and the input matrices of `runs/r2_input_matrices`, which were exported before the Tier C targets were set to the published means. For M010 and M011, the two mixtures whose specimen-level results are not public (see above), the target values that are not the published means have been removed from every commit of this repository:

- In the rows of M010 and M011 that held such a value, the target cell (`y_true`, `fc_mpa` or `flexural_strength_mpa`) is empty; the compressive target of M010 was already the published mean and is unchanged. This concerns `predictions_intervals.csv` in `runs/2026-07-28_022211_fc-ff`, `runs/2026-07-31_005139_fc-ff`, `runs/2026-07-31_142807_fc-ff` and `runs/revision_task4_conformal_tuned`, and the eight `TierC_MSU_*.csv` files in `runs/r2_input_matrices`.
- In `runs/revision_task4_conformal_tuned/comparison_vs_official.csv`, the R2, RMSE and MAE cells of the four Tier C rows are empty, because they were computed with those values.
- In `runs/r2_input_matrices/SHA256SUMS.txt`, the eight Tier C lines carry no digest, because the digests were those of the files before the cells were emptied.
- Eight figures that plotted those values are not in the repository: `msu_fc.pdf`, `msu_ff.pdf`, `parity_fc.pdf`, `parity_fs_ff.pdf`, `parity_fc.png` and `parity_ff.png` of `runs/2026-07-31_142807_fc-ff/figures`, and `parity_fc.png` and `parity_ff.png` of `runs/2026-07-31_005139_fc-ff/figures`.

Nothing else in these files was changed. The results of the article were computed with the published means of all eleven mixtures (`data/raw/tierC_targets_C6.csv`; run folders `runs/r2_part4` and later), and the figures of the same kind made with the published means are in `runs/r2_part4/figures`.

## Commit identifiers

This repository was prepared for publication from the authors' working repository. Files that are not part of this article were removed from its history, together with the cells and figures listed under "What was removed from the history". This changes the identifier of every commit; apart from those cells, the content of the files that remain is unchanged in every commit.

The Data availability statement of the article names nine commits. The table gives each of them with its identifier in the working repository, as printed in the accepted article, and its identifier in this repository.

| Run | Commit | Identifier printed in the article | This repository | This repository (full identifier) |
|---|---|---|---|---|
| extended MLP grid | code | `005fb33` | `acde2bc` | `acde2bcbc1f592bc2d5a36ccd165564b5166c498` |
| extended MLP grid | results | `3568f89` | `91183fc` | `91183fc09d9de7fa677c4d2bdb439b2b7b7039c0` |
| normalised-score intervals | code | `d793d8c` | `77bc8be` | `77bc8be37bf96c0d6b2a6e1fcc7a1cb774738a60` |
| normalised-score intervals | results | `0100d60` | `e76e51f` | `e76e51fa66a108ab19eb35dd53f4a30306eeafd4` |
| TabPFN | code | `346a33b` | `3c04a3e` | `3c04a3edfabdfaf9231fe48f341c7628c7977e35` |
| TabPFN | results | `486d2d2` | `61f1162` | `61f1162d927789646dfb15d9034a7dbc684c7ac1` |
| TabPFN | results of the repeated seed-42 run | `f5f8c4b` | `ad2e199` | `ad2e199da29a4074d4ac56d94f79336cf9319cff` |
| conformalised quantile regression | code | `554bde8` | `a9c1bd7` | `a9c1bd72c88e40a6d0fd06e16939cc4614aae497` |
| conformalised quantile regression | results | `69452ce` | `b4d831a` | `b4d831ab4233c12e610fead4b6f270c10cb9bf33` |

`docs/commit_map.tsv` gives the same map for every commit of the working branch (columns `old_commit`, `new_commit`, `status`; a commit that changed only removed files, or a merge left without content by the removal, has the status `removed`). The `run_config.json` files of the run folders record the commit of the code at run time with the identifiers of the working repository; the map translates them.

## Cite

Please cite the article given at the top of this page. The DOI of the archived release of this repository is to be added.

## Licence

The code is released under the MIT License (see `LICENSE`). The data files keep the licences of their sources, and the TabPFN outputs the licence named above (see "Data sources").
