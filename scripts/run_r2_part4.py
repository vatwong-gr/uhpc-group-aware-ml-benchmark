"""Main run on the corrected data (runs/r2_part4).

1. Benchmark: 10 algorithms x {group, random} x {FULL, NO_SIZE} x {fc, ff}, nested
   tuning as in runs/2026-07-31_142807_fc-ff; per-fold metrics, per-record predictions and the time
   each algorithm takes.
2. Grid-edge rule for SVR / MLP, applied here only: edge counts, one extension,
   rerun of the extended algorithms, edge counts again. The final grids go to
   run_config.json, where r2_part5_1 and r2_part5_4 read them.
3. Conformal with the base model tuned on the 75 % proper-training part:
   CV tier and external tiers.
4. SHAP (base model tuned on the full training set), MOR sensitivity, figures, Excel.

    python -m scripts.run_r2_part4 --out runs/r2_part4
    python -m scripts.run_r2_part4 --mock --out runs/r2_part4_mock

--mock runs every step with one value per grid parameter, to check the chain end
to end, and times one outer fold of every algorithm with its full grid to estimate
the run time of this run and of r2_part5_4. Mock outputs are not results.
"""

import argparse
import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, GroupKFold

from scripts import data_prep as dp
from scripts import models as M
from scripts import r2_conformal as RC
from scripts import r2_tiers as T
from scripts.evaluate import run_benchmark, summarise
from scripts.r2_grid_edge import RULE, edge_counts, extend_grids
from scripts.r2_inputs import model_inputs
from scripts.revision_provenance import record_environment, require_clean

PROTOCOL_SHA256 = "28a0c5e30a7556ef9df11a44c9a17a38262d9fabdcb4ea30760a4585014022df"
PATCH_SHA256 = "376d64f991aeb4681b964f5744ea6bddeb88deb076a55ec86550de2c8d335314"
TARGETS = ("fc", "ff")
SIZE_CONFIGS = ("FULL", "NO_SIZE")
SPLIT_MODES = ("group", "random")
CONFIG = yaml.safe_load(open("config.yaml"))
SEED = CONFIG["seed"]
OUTER, INNER = CONFIG["cv"]["outer_folds"], CONFIG["cv"]["inner_folds"]


def default_grids():
    return {n: space for n, (_, space) in M.get_algorithms(["x"], [], random_state=SEED).items()}


def trimmed(grids):
    """Mock grids: one value per parameter, numeric where the grid has one, so the
    grid-edge rule has something to count."""
    def first(values):
        numeric = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
        return (numeric or values)[:1]
    return {n: {k: first(v) for k, v in space.items()} for n, space in grids.items()}


def jsonable(grids):
    return {n: {k: [list(x) if isinstance(x, tuple) else x for x in v] for k, v in space.items()}
            for n, space in grids.items()}


def benchmark(grids, names=None, with_stack=True):
    """One pass. Each algorithm runs on its own, over the same fixed folds, so its
    results equal a combined call and its time can be recorded."""
    metrics, assigns, preds, times = [], [], [], []
    for target in TARGETS:
        df = dp.load_training(target)
        groups = dp.get_groups(df, target).to_numpy()
        df = df.set_index("row_id")
        for size in SIZE_CONFIGS:
            X, y, num, cat = dp.build_X_y(df, target, size)
            algos = M.get_algorithms(num, cat, random_state=SEED, grids=grids)
            jobs = [(n, {n: algos[n]}, False) for n in (names or algos)]
            if with_stack:
                jobs.append(("Stack", {}, True))
            for mode in SPLIT_MODES:
                for name, algo, stack in jobs:
                    start = time.time()
                    per_fold, fa = run_benchmark(
                        X, y, groups, algo, target=target, split_mode=mode, size_config=size,
                        n_splits=OUTER, tune=True, inner_splits=INNER, seed=SEED,
                        numeric_cols=num, categorical_cols=cat, include_stacking=stack,
                        predictions_out=preds)
                    times.append({"target": target, "size_config": size, "split_mode": mode,
                                  "algorithm": name, "seconds": round(time.time() - start, 1)})
                    print(f"[part4] {target} {size} {mode} {name}: {times[-1]['seconds']} s")
                    metrics.append(per_fold)
                    assigns.append(fa.assign(size_config=size))
    return (pd.concat(metrics, ignore_index=True), pd.concat(assigns, ignore_index=True),
            pd.DataFrame(preds), pd.DataFrame(times))


def conformal(base_name, grids):
    """CV tier and external tiers with the base model tuned on the 75 % part."""
    mats = model_inputs()
    base = lambda num, cat: M.get_algorithms(num, cat, random_state=SEED, grids=grids)[base_name]
    rows, fits = [], []
    for target in TARGETS:
        for build in (T.cv_tier, T.external_tiers):
            r, f = build(mats, target, base)
            rows.append(r)
            fits += f
    intervals = pd.concat(rows, ignore_index=True)
    return intervals, T.summarise(intervals), pd.DataFrame(fits)


def shap_tuned(out, base_name, grids):
    """SHAP for the base model tuned on the full training set (FULL), fitted on all rows."""
    from scripts.shap_analysis import run_shap
    params = {}
    for target in TARGETS:
        df = dp.load_training(target)
        X, y, num, cat = dp.build_X_y(df, target, "FULL")
        pipe, space = M.get_algorithms(num, cat, random_state=SEED, grids=grids)[base_name]
        model, best = RC.tune_and_fit(pipe, space, X, y, dp.get_groups(df, target).to_numpy())
        run_shap(out, target, base_name, seed=SEED, pipeline=model)
        params[target] = str(best)
    return params


def timing_probe(grids):
    """One outer fold of every algorithm with its full grid (fc, FULL, group arm)."""
    df = dp.load_training("fc")
    groups = dp.get_groups(df, "fc").to_numpy()
    X, y, num, cat = dp.build_X_y(df.set_index("row_id"), "fc", "FULL")
    tr, _ = next(GroupKFold(n_splits=OUTER).split(X, y, groups))
    rows = []
    for name, (pipe, space) in M.get_algorithms(num, cat, random_state=SEED, grids=grids).items():
        inner = list(GroupKFold(n_splits=INNER).split(X.iloc[tr], y.iloc[tr], groups[tr]))
        start = time.time()
        GridSearchCV(clone(pipe), space, cv=inner, scoring="neg_root_mean_squared_error",
                     n_jobs=-1, refit=True).fit(X.iloc[tr], y.iloc[tr])
        rows.append({"algorithm": name, "seconds_one_fold": time.time() - start})
    start = time.time()     # Stack has no grid; time all 5 folds and divide
    run_benchmark(X, y, groups, {}, target="fc", split_mode="group", size_config="FULL",
                  n_splits=OUTER, tune=True, inner_splits=INNER, seed=SEED,
                  numeric_cols=num, categorical_cols=cat, include_stacking=True)
    rows.append({"algorithm": "Stack", "seconds_one_fold": (time.time() - start) / OUTER})
    return pd.DataFrame(rows)


def estimate(probe, base_name):
    """Rough hours, scaling the fc fold time by folds, arms, sizes and the ff share."""
    n_fc, n_ff = len(dp.load_training("fc")), len(dp.load_training("ff"))
    both_targets = 1 + n_ff / n_fc
    one_fold = probe.seconds_one_fold.sum()
    edge = probe[probe.algorithm.isin(RULE)].seconds_one_fold.sum()
    conf = probe[probe.algorithm == base_name].seconds_one_fold.sum()
    bench = one_fold * OUTER * len(SPLIT_MODES) * len(SIZE_CONFIGS) * both_targets
    rerun = edge * OUTER * len(SPLIT_MODES) * len(SIZE_CONFIGS) * both_targets
    conformal_s = conf * (OUTER + 3) * both_targets       # CV folds, 2 external fits, SHAP
    rep = one_fold * OUTER * len(SPLIT_MODES) * both_targets
    return {"part4_hours_no_extension": round((bench + conformal_s) / 3600, 2),
            "part4_hours_if_svr_and_mlp_extend": round((bench + rerun + conformal_s) / 3600, 2),
            "part5_4_hours_10_repeats": round(10 * rep / 3600, 2),
            "part5_4_hours_5_repeats": round(5 * rep / 3600, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="CatBoost", help="conformal / SHAP base model (protocol: CatBoost)")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    git = require_clean(args.allow_dirty)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    record_environment(out)
    started = time.time()

    grids0 = default_grids()
    run_grids = trimmed(grids0) if args.mock else None

    # 1. benchmark, first pass
    per_fold, assigns, preds, times = benchmark(run_grids)

    # 2. grid-edge rule, once
    rule_grids = {n: (run_grids or grids0)[n] for n in RULE}
    counts_before = edge_counts(per_fold, rule_grids)
    final_rule_grids, extensions = extend_grids(counts_before, rule_grids)
    counts = [counts_before.assign(phase="before")]
    if extensions:
        redo = sorted({e["algorithm"] for e in extensions})
        per_fold.to_csv(out / "cv_metrics_first_pass.csv", index=False)
        preds.to_csv(out / "cv_predictions_first_pass.csv", index=False)
        pf2, _, preds2, t2 = benchmark({**(run_grids or {}), **final_rule_grids}, names=redo, with_stack=False)
        counts.append(edge_counts(pf2, final_rule_grids).assign(phase="after"))
        per_fold = pd.concat([per_fold[~per_fold.algorithm.isin(redo)], pf2], ignore_index=True)
        preds = pd.concat([preds[~preds.algorithm.isin(redo)], preds2], ignore_index=True)
        times = pd.concat([times, t2.assign(algorithm=t2.algorithm + " (extended grid)")], ignore_index=True)
    pd.concat(counts, ignore_index=True).to_csv(out / "grid_edge_counts.csv", index=False)
    final_grids = {**grids0, **(run_grids or {}), **final_rule_grids}

    per_fold.to_csv(out / "cv_metrics.csv", index=False)
    summarise(per_fold).to_csv(out / "cv_summary.csv", index=False)
    preds.to_csv(out / "cv_predictions.csv", index=False)
    for mode, name in (("group", "fold_assignments.csv"), ("random", "fold_assignments_random.csv")):
        (assigns[assigns.split_mode == mode].drop(columns=["split_mode"]).drop_duplicates()
         .to_csv(out / name, index=False))
    times.to_csv(out / "timings.csv", index=False)

    # 3. conformal
    intervals, coverage, fits = conformal(args.base, final_grids)
    intervals.to_csv(out / "predictions_intervals.csv", index=False)
    coverage.to_csv(out / "coverage_summary.csv", index=False)
    fits.to_csv(out / "conformal_fits.csv", index=False)
    print(coverage.round(3).to_string(index=False))

    # 4. SHAP, MOR sensitivity, figures, Excel
    shap_params = shap_tuned(out, args.base, final_grids)
    from scripts.sensitivity_mor import build_sensitivity_mor
    from scripts.visualize import generate_all
    from scripts.build_excel_summary import build as build_xlsx
    build_sensitivity_mor(out)
    figures = generate_all(out, targets=TARGETS)
    build_xlsx(out)

    probe = est = None
    if args.mock:
        probe = timing_probe(grids0)
        probe.to_csv(out / "timing_probe.csv", index=False)
        est = estimate(probe, args.base)

    c6_path = dp.DATA_DIR / dp.C6_FILE
    run_config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "purpose": "R2 Part 4 (protocol c)" + (" -- MOCK, not results" if args.mock else ""),
        "protocol_sha256": PROTOCOL_SHA256, "patch_sha256": PATCH_SHA256,
        "corrections": {
            "C0_C1_C4_C5": "load time, scripts/data_prep.py (R2_CORRECTIONS = %s)" % dp.R2_CORRECTIONS,
            "rows_removed": {k: list(v) for k, v in dp.R2_DROPPED.items()},
            "C6": {"rule": dp.C6_RULE, "file": dp.C6_FILE,
                   "sha256": hashlib.sha256(c6_path.read_bytes()).hexdigest()},
        },
        "seed": SEED, "outer_folds": OUTER, "inner_folds": INNER,
        "size_configs": list(SIZE_CONFIGS), "split_modes": list(SPLIT_MODES),
        "xgboost_n_jobs": M.XGB_N_JOBS, "cpu_threads": os.cpu_count(),
        "grid_edge": {"min_folds": 3, "extensions": extensions,
                      "grids_before": jsonable(rule_grids), "grids_after": jsonable(final_rule_grids)},
        "final_grids": jsonable(final_grids),
        "conformal": {"base": args.base, "alpha": RC.ALPHA, "calib_size": RC.CALIB_SIZE,
                      "tuning": "inner GroupKFold(3) on the 75 % proper-training part only",
                      "mondrian": False},
        "shap": {"base": args.base, "tuned_on": "full training set (FULL)", "best_params": shap_params},
        "figures": [str(Path(f).name) for f in figures],
        "minutes_total": round((time.time() - started) / 60, 1),
        "mock_estimate_hours": est,
        "git": git,
    }
    (out / "run_config.json").write_text(json.dumps(run_config, indent=2, default=str))
    print(f"\n[part4] done in {run_config['minutes_total']} min -> {out}/")
    if est:
        print("[part4] estimate (hours):", json.dumps(est, indent=2))


if __name__ == "__main__":
    main()
