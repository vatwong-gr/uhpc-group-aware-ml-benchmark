"""Run r2_part5_2b: sensitivity of the conformal results to the 75/25 calibration split.

The three tuned base models of r2_part4 and r2_part5_2 (CatBoost, XGBoost, ExtraTrees), with
the final grids of r2_part4, every tier and subset, fc and ff. Only the seed of the
group-wise proper-training / calibration split varies (42-51); the outer folds,
the inner tuning folds and the model random_state stay at 42.

Seed 42 is run first for each base model and must reproduce the covered counts
of r2_part4 (CatBoost) and r2_part5_2 (XGBoost, ExtraTrees); the run stops if it does not.

    python -m scripts.run_r2_part5_2b --out runs/r2_part5_2b
"""

import argparse
import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from scripts import data_prep as dp
from scripts import models as M
from scripts import r2_tiers as T
from scripts.r2_final_grids import PART4_DIR, load_final_grids
from scripts.r2_inputs import model_inputs
from scripts.revision_provenance import record_environment, require_clean
from scripts.run_r2_part4 import SEED, TARGETS

BASES = ("CatBoost", "XGBoost", "ExtraTrees")
SEEDS = tuple(range(42, 52))
REFERENCE = {"CatBoost": "runs/r2_part4/coverage_summary.csv",
             "XGBoost": "runs/r2_part5_2/XGBoost/coverage_summary.csv",
             "ExtraTrees": "runs/r2_part5_2/ExtraTrees/coverage_summary.csv"}
KEY = ["target", "tier", "subset"]


def one_run(mats, base_name, grids, seed):
    """CV tier and external tiers for one base model and one calibration seed."""
    base = lambda num, cat: M.get_algorithms(num, cat, random_state=SEED,
                                             grids={base_name: grids[base_name]})[base_name]
    rows, fits = [], []
    for target in TARGETS:
        for build in (T.cv_tier, T.external_tiers):
            r, f = build(mats, target, base, seed=seed)
            rows.append(r)
            fits += f
    rows = pd.concat(rows, ignore_index=True)
    return rows, T.summarise(rows), pd.DataFrame(fits)


def check_seed42(coverage, base_name):
    """Covered counts at seed 42 must equal the earlier run of the same base model."""
    ref = pd.read_csv(REFERENCE[base_name])
    both = coverage[KEY + ["covered"]].merge(ref[KEY + ["covered"]], on=KEY, suffixes=("", "_ref"))
    assert len(both) == len(coverage) == len(ref), f"{base_name}: reported sets differ from {REFERENCE[base_name]}"
    mismatch = both[both.covered != both.covered_ref]
    assert mismatch.empty, f"{base_name} seed 42 does not reproduce {REFERENCE[base_name]}:\n{mismatch}"
    return both.assign(base=base_name)


def over_runs(by_seed, keys):
    """Median, min and max of coverage, covered count and mean width over the runs."""
    stats = by_seed.groupby(keys + KEY, sort=False).agg(
        runs=("seed", "size"), n=("n", "first"),
        coverage_median=("coverage", "median"), coverage_min=("coverage", "min"), coverage_max=("coverage", "max"),
        covered_median=("covered", "median"), covered_min=("covered", "min"), covered_max=("covered", "max"),
        width_median=("mean_width", "median"), width_min=("mean_width", "min"), width_max=("mean_width", "max"))
    return stats.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--part4", default=str(PART4_DIR))
    ap.add_argument("--bases", nargs="+", default=list(BASES))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    assert args.seeds[0] == 42, "seed 42 runs first, to check reproduction"

    git = require_clean(args.allow_dirty)
    grids, grids_source = load_final_grids(args.part4)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    record_environment(out)
    started = time.time()

    mats = model_inputs()
    rows, coverage, fits, checks, times = [], [], [], [], []
    for base_name in args.bases:
        for seed in args.seeds:
            start = time.time()
            r, c, f = one_run(mats, base_name, grids, seed)
            if seed == 42:
                checks.append(check_seed42(c, base_name))
                print(f"[5.2b] {base_name} seed 42 reproduces {REFERENCE[base_name]}")
            tag = {"base": base_name, "seed": seed}
            rows.append(r.assign(**tag))
            coverage.append(c.assign(**tag))
            fits.append(f.assign(**tag))
            times.append({**tag, "seconds": round(time.time() - start, 1)})
            print(f"[5.2b] {base_name} seed {seed}: {times[-1]['seconds']} s")

    by_seed = pd.concat(coverage, ignore_index=True)
    pd.concat(rows, ignore_index=True).to_csv(out / "predictions_intervals.csv", index=False)
    pd.concat(fits, ignore_index=True).to_csv(out / "conformal_fits.csv", index=False)
    by_seed.to_csv(out / "coverage_by_seed.csv", index=False)
    overall = over_runs(by_seed, [])
    overall.to_csv(out / "coverage_over_runs.csv", index=False)
    over_runs(by_seed, ["base"]).to_csv(out / "coverage_over_runs_by_base.csv", index=False)
    pd.concat(checks, ignore_index=True).to_csv(out / "seed42_check.csv", index=False)
    pd.DataFrame(times).to_csv(out / "timings.csv", index=False)
    print(overall[KEY + ["runs", "n", "covered_median", "covered_min", "covered_max",
                         "coverage_median", "width_median"]].round(3).to_string(index=False))

    c6_path = dp.DATA_DIR / dp.C6_FILE
    run_config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "purpose": "R2 Part 5.2b: conformal results across 75/25 calibration-split seeds",
        "bases": args.bases, "seeds": args.seeds,
        "varied": "seed of the group-wise 75/25 proper-training / calibration split only",
        "fixed": {"outer_folds": "GroupKFold(5), no shuffle", "inner_tuning": "GroupKFold(3) on the 75 % part",
                  "model_random_state": SEED},
        "grids": {b: {k: [list(x) if isinstance(x, tuple) else x for x in v] for k, v in grids[b].items()}
                  for b in args.bases},
        "grids_source": grids_source,
        "seed42_reference": {b: REFERENCE[b] for b in args.bases},
        "corrections": {"C0_C1_C4_C5": "load time (data_prep.R2_CORRECTIONS = %s)" % dp.R2_CORRECTIONS,
                        "C6": {"file": dp.C6_FILE, "sha256": hashlib.sha256(c6_path.read_bytes()).hexdigest()}},
        "cpu_threads": os.cpu_count(),
        "minutes_total": round((time.time() - started) / 60, 1),
        "git": git,
    }
    (out / "run_config.json").write_text(json.dumps(run_config, indent=2, default=str))
    print(f"\n[5.2b] done in {run_config['minutes_total']} min -> {out}/")


if __name__ == "__main__":
    main()
