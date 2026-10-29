"""R2 Part 5.5: group benchmark on V1 as published (protocol, part 5.5).

CatBoost, XGBoost, ExtraTrees and Stack, FULL, fc and ff, nested tuning as in
Part 4 with Part 4's final grids, XGBoost thread pin kept. With --as-published
(answer of 20 Oct) C1 and C5 are switched off for V1 only, the rows must be fc
618 and ff 316, and the switch is written to run_config.json. Without it the
corrections stay on (the default), which reproduces Part 4 for these models.

    python -m scripts.run_r2_part5_5 --as-published --out runs/r2_part5_5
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
from scripts.run_r2_part4 import INNER, OUTER, SEED, TARGETS

BASES = ("CatBoost", "XGBoost", "ExtraTrees")      # plus Stack
PUBLISHED_ROWS = {"fc": 618, "ff": 316}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--as-published", action="store_true", help="V1 without C1 and C5 (5.5)")
    ap.add_argument("--part4", default=str(PART4_DIR))
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    git = require_clean(args.allow_dirty)
    grids, grids_source = load_final_grids(args.part4)
    dp.V1_AS_PUBLISHED = args.as_published
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    record_environment(out)
    started = time.time()

    metrics, assigns, preds, times, rows = [], [], [], [], {}
    for target in TARGETS:
        df = dp.load_training(target)
        rows[target] = len(df)
        if args.as_published:
            assert len(df) == PUBLISHED_ROWS[target], f"{target}: {len(df)} rows, as published is {PUBLISHED_ROWS[target]}"
        groups = dp.get_groups(df, target).to_numpy()
        X, y, num, cat = dp.build_X_y(df.set_index("row_id"), target, "FULL")
        algos = M.get_algorithms(num, cat, random_state=SEED, grids={b: grids[b] for b in BASES})
        jobs = [(b, {b: algos[b]}, False) for b in BASES] + [("Stack", {}, True)]
        for name, algo, stack in jobs:
            start = time.time()
            per_fold, fa = run_benchmark(
                X, y, groups, algo, target=target, split_mode="group", size_config="FULL",
                n_splits=OUTER, tune=True, inner_splits=INNER, seed=SEED,
                numeric_cols=num, categorical_cols=cat, include_stacking=stack, predictions_out=preds)
            times.append({"target": target, "algorithm": name, "seconds": round(time.time() - start, 1)})
            print(f"[5.5] {target} {name}: {times[-1]['seconds']} s")
            metrics.append(per_fold)
            assigns.append(fa)

    metrics = pd.concat(metrics, ignore_index=True)
    summary = summarise(metrics)
    metrics.to_csv(out / "cv_metrics.csv", index=False)
    summary.to_csv(out / "cv_summary.csv", index=False)
    pd.DataFrame(preds).to_csv(out / "cv_predictions.csv", index=False)
    pd.concat(assigns, ignore_index=True).drop(columns=["split_mode"]).drop_duplicates().to_csv(
        out / "fold_assignments.csv", index=False)
    pd.DataFrame(times).to_csv(out / "timings.csv", index=False)

    # next to Part 4 (corrected data), same algorithms, group / FULL
    p4 = pd.read_csv(Path(args.part4) / "cv_summary.csv")
    p4 = p4[(p4.split_mode == "group") & (p4.size_config == "full")]
    key = ["target", "algorithm"]
    comparison = summary[key + ["R2_mean", "R2_sd", "RMSE_mean"]].merge(
        p4[key + ["R2_mean", "R2_sd", "RMSE_mean"]], on=key, suffixes=("", "_part4"))
    comparison["R2_diff"] = comparison.R2_mean - comparison.R2_mean_part4
    comparison.to_csv(out / "comparison_with_part4.csv", index=False)
    print(comparison.round(3).to_string(index=False))

    run_config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "purpose": "R2 Part 5.5: group benchmark on V1 " + ("as published (no C1, no C5)" if args.as_published else "with corrections"),
        "as_published": args.as_published,
        "corrections_off_for_V1": ["C1", "C5"] if args.as_published else [],
        "rows": rows, "algorithms": list(BASES) + ["Stack"],
        "benchmark": {"split": "group", "features": "FULL", "outer": f"GroupKFold({OUTER})",
                      "inner": f"GroupKFold({INNER})"},
        "grids": {b: {k: list(v) for k, v in grids[b].items()} for b in BASES},
        "grids_source": grids_source, "xgboost_n_jobs": M.XGB_N_JOBS,
        "seed": SEED, "cpu_threads": os.cpu_count(),
        "minutes_total": round((time.time() - started) / 60, 1),
        "git": git,
    }
    (out / "run_config.json").write_text(json.dumps(run_config, indent=2, default=str))
    print(f"\n[5.5] done in {run_config['minutes_total']} min -> {out}/")


if __name__ == "__main__":
    main()
