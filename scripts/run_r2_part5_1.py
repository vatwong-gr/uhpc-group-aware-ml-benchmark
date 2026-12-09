"""Run r2_part5_1: K1 and K2 group keys for all 10 algorithms.

The keys come from scripts/revision_task1_grouping.py (group_ids, unchanged); that
script itself is left as it was, so the results of runs/revision_task1_grouping stay reproducible.
Group benchmark, FULL, nested tuning with the inner folds on the same key, and
the final grids of runs/r2_part4 passed to get_algorithms(grids=...) without re-applying the
grid-edge rule. The exact key runs first and must reproduce the group / FULL
results of r2_part4; the random-minus-K1 difference is computed from the two runs.

    python -m scripts.run_r2_part5_1 --out runs/r2_part5_1
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from scripts import data_prep as dp
from scripts import models as M
from scripts.evaluate import run_benchmark, summarise
from scripts.r2_final_grids import PART4_DIR, load_final_grids
from scripts.revision_provenance import record_environment, require_clean
from scripts.revision_task1_grouping import K1_COLS, K2_RULES, group_ids, k2_rounding_table
from scripts.run_r2_part4 import INNER, OUTER, SEED, TARGETS

KEYS = ("exact", "K1", "K2")
N_ALGORITHMS = 10           # 9 from get_algorithms + Stack
REPRO_TOL = 1e-3            # RandomForest / ExtraTrees max_depth ties move R2 far less than this


def run_key(df, target, key, grids, preds):
    """Group benchmark of every algorithm under one key; returns metrics, folds, timings."""
    groups = group_ids(df, target, key)
    X, y, num, cat = dp.build_X_y(df.set_index("row_id"), target, "FULL")
    algos = M.get_algorithms(num, cat, random_state=SEED, grids=grids)
    jobs = [(n, {n: algos[n]}, False) for n in algos] + [("Stack", {}, True)]
    assert len(jobs) == N_ALGORITHMS, f"{len(jobs)} algorithms available, protocol needs {N_ALGORITHMS}"
    metrics, assigns, times = [], [], []
    for name, algo, stack in jobs:
        start, before = time.time(), len(preds)
        per_fold, fa = run_benchmark(
            X, y, groups, algo, target=target, split_mode="group", size_config="FULL",
            n_splits=OUTER, tune=True, inner_splits=INNER, seed=SEED,
            numeric_cols=num, categorical_cols=cat, include_stacking=stack, predictions_out=preds)
        for p in preds[before:]:
            p["group_key"] = key
        times.append({"target": target, "group_key": key, "algorithm": name,
                      "seconds": round(time.time() - start, 1)})
        print(f"[5.1] {target} {key} {name}: {times[-1]['seconds']} s")
        metrics.append(per_fold.assign(group_key=key))
        assigns.append(fa.assign(group_key=key))
    sizes = pd.Series(groups).value_counts()
    count = {"target": target, "group_key": key, "n_groups": sizes.size,
             "largest_group": int(sizes.max()), "n_rows": len(groups)}
    return pd.concat(metrics), pd.concat(assigns), pd.DataFrame(times), count


def reproduction_check(summary_exact, part4_dir):
    """Exact key against runs/r2_part4 (group / FULL): mean R2 per target and algorithm."""
    p4 = pd.read_csv(Path(part4_dir) / "cv_summary.csv")
    p4 = p4[(p4.split_mode == "group") & (p4.size_config == "full")]
    key = ["target", "algorithm"]
    check = summary_exact[key + ["R2_mean"]].merge(p4[key + ["R2_mean"]], on=key, suffixes=("", "_part4"))
    check["R2_diff"] = check.R2_mean - check.R2_mean_part4
    return check


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--part4", default=str(PART4_DIR))
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    git = require_clean(args.allow_dirty)
    grids, grids_source = load_final_grids(args.part4)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    record_environment(out)
    started = time.time()

    frames = {t: dp.load_training(t) for t in TARGETS}
    metrics, assigns, times, counts, preds = [], [], [], [], []
    for key in KEYS:
        for target in TARGETS:
            m, a, t, c = run_key(frames[target], target, key, grids, preds)
            metrics.append(m); assigns.append(a); times.append(t); counts.append(c)
        if key == "exact":
            done = pd.concat(metrics, ignore_index=True)
            check = reproduction_check(summarise(done), args.part4)
            check.to_csv(out / "reproduction_check.csv", index=False)
            worst = check.R2_diff.abs().max()
            print(f"[5.1] exact key vs Part 4: {len(check)} target x algorithm, largest |R2 diff| {worst:.2e}")
            ran = done.groupby(["target", "algorithm"]).ngroups
            assert len(check) == ran and check.R2_diff.notna().all() and worst <= REPRO_TOL, \
                "exact key does not reproduce Part 4; stopping before K1 / K2"

    metrics = pd.concat(metrics, ignore_index=True)
    summary = pd.concat([summarise(metrics[metrics.group_key == k]).assign(group_key=k) for k in KEYS],
                        ignore_index=True)
    metrics.to_csv(out / "cv_metrics.csv", index=False)
    summary.to_csv(out / "cv_summary.csv", index=False)
    pd.DataFrame(preds).to_csv(out / "cv_predictions.csv", index=False)
    pd.concat(assigns, ignore_index=True).drop_duplicates().to_csv(out / "fold_assignments.csv", index=False)
    pd.concat(times, ignore_index=True).to_csv(out / "timings.csv", index=False)
    pd.DataFrame(counts).to_csv(out / "group_counts.csv", index=False)
    k2_rounding_table(frames).to_csv(out / "K2_rounding_table.csv", index=False)

    wide = summary.pivot_table(index=["target", "algorithm"], columns="group_key", values="R2_mean")[list(KEYS)]
    print(pd.DataFrame(counts).to_string(index=False))
    print(wide.round(3).to_string())

    run_config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "purpose": "R2 Part 5.1: K1 and K2 group keys, all 10 algorithms (protocol 5.1)",
        "keys": {"K1": K1_COLS, "K2": {c: s for c, s in K2_RULES.items()},
                 "source": "scripts/revision_task1_grouping.py (group_ids), unchanged"},
        "benchmark": {"split": "group", "features": "FULL", "outer": f"GroupKFold({OUTER}) on the key",
                      "inner": f"GroupKFold({INNER}) on the same key", "algorithms": N_ALGORITHMS},
        "grids": {n: {k: [list(x) if isinstance(x, tuple) else x for x in v] for k, v in s.items()}
                  for n, s in grids.items()},
        "grids_source": grids_source, "grid_edge_rule": "not applied again (protocol answer 4)",
        "reproduction_check": {"reference": "Part 4 cv_summary.csv, group / FULL", "tolerance_R2": REPRO_TOL,
                               "largest_abs_diff": float(check.R2_diff.abs().max())},
        "corrections": "C0-C6 at load time (data_prep.R2_CORRECTIONS = %s)" % dp.R2_CORRECTIONS,
        "seed": SEED, "cpu_threads": os.cpu_count(), "xgboost_n_jobs": M.XGB_N_JOBS,
        "minutes_total": round((time.time() - started) / 60, 1),
        "git": git,
    }
    (out / "run_config.json").write_text(json.dumps(run_config, indent=2, default=str))
    print(f"\n[5.1] done in {run_config['minutes_total']} min -> {out}/")


if __name__ == "__main__":
    main()
