"""Run r2_part5_4: repeated cross-validation for the optimism gap.

Ten repeats, seeds 42-51. In each repeat both arms use the same seed:
GroupKFold(5, shuffle=True) and KFold(5, shuffle=True), so they pair up repeat
by repeat. All 10 algorithms, FULL, fc and ff, nested tuning as in the benchmark
with the final grids of r2_part4; the models keep random_state 42. The random arm at
seed 42 is the random arm of r2_part4 and must reproduce it before the other repeats
run. Results are written after every repeat. The confidence
intervals are computed afterwards from the per-repeat, per-fold scores.

    python -m scripts.run_r2_part5_4 --out runs/r2_part5_4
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

SEEDS = tuple(range(42, 52))
SPLIT_MODES = ("group", "random")
N_ALGORITHMS = 10           # 9 from get_algorithms + Stack
REPRO_TOL = 1e-3            # RandomForest / ExtraTrees max_depth ties move R2 far less than this


def run_repeat(frames, seed, grids, preds):
    """Both arms with one seed, every algorithm, both targets."""
    metrics, assigns, times = [], [], []
    for target in TARGETS:
        df = frames[target]
        groups = dp.get_groups(df, target).to_numpy()
        X, y, num, cat = dp.build_X_y(df.set_index("row_id"), target, "FULL")
        algos = M.get_algorithms(num, cat, random_state=SEED, grids=grids)
        jobs = [(n, {n: algos[n]}, False) for n in algos] + [("Stack", {}, True)]
        assert len(jobs) == N_ALGORITHMS, f"{len(jobs)} algorithms available, protocol needs {N_ALGORITHMS}"
        for mode in SPLIT_MODES:
            for name, algo, stack in jobs:
                start, before = time.time(), len(preds)
                per_fold, fa = run_benchmark(
                    X, y, groups, algo, target=target, split_mode=mode, size_config="FULL",
                    n_splits=OUTER, tune=True, inner_splits=INNER, seed=seed,
                    numeric_cols=num, categorical_cols=cat, include_stacking=stack,
                    predictions_out=preds, group_shuffle=True)
                for p in preds[before:]:
                    p["seed"] = seed
                times.append({"seed": seed, "target": target, "split_mode": mode, "algorithm": name,
                              "seconds": round(time.time() - start, 1)})
                metrics.append(per_fold.assign(seed=seed))
                assigns.append(fa.assign(seed=seed))
    return pd.concat(metrics), pd.concat(assigns), pd.DataFrame(times)


def reproduction_check(metrics_42, part4_dir):
    """Random arm at seed 42 against the random arm of r2_part4 (FULL), mean R2."""
    mine = summarise(metrics_42[metrics_42.split_mode == "random"])
    p4 = pd.read_csv(Path(part4_dir) / "cv_summary.csv")
    p4 = p4[(p4.split_mode == "random") & (p4.size_config == "full")]
    key = ["target", "algorithm"]
    check = mine[key + ["R2_mean"]].merge(p4[key + ["R2_mean"]], on=key, how="outer", suffixes=("", "_part4"))
    check["R2_diff"] = check.R2_mean - check.R2_mean_part4
    return check


def gap_table(metrics):
    """Optimism gap per repeat: random minus group mean R2, paired by seed."""
    s = metrics.groupby(["seed", "target", "algorithm", "split_mode"]).R2.mean().unstack("split_mode")
    gaps = (s["random"] - s["group"]).rename("gap").reset_index()
    over = gaps.groupby(["target", "algorithm"]).gap.agg(["mean", "std", "min", "max", "count"]).reset_index()
    return gaps, over


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--part4", default=str(PART4_DIR))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    assert args.seeds[0] == 42, "seed 42 runs first: its random arm is checked against Part 4"

    git = require_clean(args.allow_dirty)
    grids, grids_source = load_final_grids(args.part4)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    record_environment(out)
    started = time.time()

    frames = {t: dp.load_training(t) for t in TARGETS}
    metrics, assigns, times, preds, check = [], [], [], [], None
    for seed in args.seeds:
        t0 = time.time()
        m, a, t = run_repeat(frames, seed, grids, preds)
        metrics.append(m); assigns.append(a); times.append(t)
        if seed == 42:
            check = reproduction_check(m, args.part4)
            check.to_csv(out / "reproduction_check.csv", index=False)
            worst = check.R2_diff.abs().max()
            print(f"[5.4] seed 42 random arm vs Part 4: largest |R2 diff| {worst:.2e}")
            # outer join: an algorithm missing on either side leaves a gap here
            assert check.R2_diff.notna().all() and worst <= REPRO_TOL, \
                "seed 42 does not reproduce Part 4's random arm; stopping"

        # written after every repeat, so a stop loses at most one repeat
        all_m = pd.concat(metrics, ignore_index=True)
        all_m.to_csv(out / "cv_metrics.csv", index=False)
        pd.concat([summarise(all_m[all_m.seed == s]).assign(seed=s) for s in all_m.seed.unique()],
                  ignore_index=True).to_csv(out / "cv_summary_by_seed.csv", index=False)
        pd.DataFrame(preds).to_csv(out / "cv_predictions.csv", index=False)
        pd.concat(assigns, ignore_index=True).drop_duplicates().to_csv(out / "fold_assignments.csv", index=False)
        pd.concat(times, ignore_index=True).to_csv(out / "timings.csv", index=False)
        print(f"[5.4] seed {seed} done in {(time.time() - t0) / 60:.1f} min")

    gaps, over = gap_table(all_m)
    gaps.to_csv(out / "optimism_gap_by_seed.csv", index=False)
    over.to_csv(out / "optimism_gap_over_repeats.csv", index=False)
    print(over.round(3).to_string(index=False))

    run_config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "purpose": "R2 Part 5.4: repeated CV, paired grouped and random arms (protocol 5.4)",
        "seeds": args.seeds,
        "outer": {"group": f"GroupKFold({OUTER}, shuffle=True, random_state=seed)",
                  "random": f"KFold({OUTER}, shuffle=True, random_state=seed)"},
        "inner": {"group": f"GroupKFold({INNER})", "random": f"KFold({INNER}, shuffle=True, random_state=seed)"},
        "model_random_state": SEED, "features": "FULL", "algorithms": N_ALGORITHMS,
        "grids": {n: {k: [list(x) if isinstance(x, tuple) else x for x in v] for k, v in s.items()}
                  for n, s in grids.items()},
        "grids_source": grids_source, "grid_edge_rule": "not applied again (protocol answer 4)",
        "reproduction_check": {"reference": "Part 4 cv_summary.csv, random / FULL", "seed": 42,
                               "tolerance_R2": REPRO_TOL, "largest_abs_diff": float(check.R2_diff.abs().max())},
        "corrections": "C0-C6 at load time (data_prep.R2_CORRECTIONS = %s)" % dp.R2_CORRECTIONS,
        "xgboost_n_jobs": M.XGB_N_JOBS, "cpu_threads": os.cpu_count(),
        "minutes_total": round((time.time() - started) / 60, 1),
        "git": git,
    }
    (out / "run_config.json").write_text(json.dumps(run_config, indent=2, default=str))
    print(f"\n[5.4] done in {run_config['minutes_total']} min -> {out}/")


if __name__ == "__main__":
    main()
