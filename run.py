"""
run.py  (M1 version)
--------------------
Entry point for the P_ML01 benchmark.

Usage:
    python run.py --target fc          # one target
    python run.py --target both        # fc then ff
    python run.py --target fc --tune   # M2 mode: nested tuning ON
    python run.py --target fc --random-arm   # add the plain-KFold arm

Each invocation writes a self-contained per-run folder:
    runs/<timestamp>_<target(s)>/
        cv_metrics.csv        per-fold rows (M4 file 1)
        cv_summary.csv        mean +/- sd (ddof=1) leaderboard
        fold_assignments.csv  row -> group_id -> outer fold (M4 file 2)
        environment.txt       pip freeze + seed (M4 file 4)
        run_config.json       exact settings + verified input hashes

Pipeline order per target: verify hashes -> load + flag-drop -> build
group_id (GROUPING_SPEC, acceptance counts enforced) -> benchmark.
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from scripts.verify_data import verify_required
from scripts.data_prep import (load_training, get_groups, build_X_y,
                               V1_FILE, DATA_DIR)
from scripts.models import get_algorithms
from scripts.evaluate import run_benchmark, summarise

CONFIG = yaml.safe_load(Path("config.yaml").read_text())


def run_target(target, *, tune, random_arm, size_configs, verified_hashes):
    seed = CONFIG["seed"]
    df = load_training(target, verify=False)  # verified once in main()
    gid = get_groups(df, target)              # enforces GROUPING_SPEC counts
    groups = gid.to_numpy()
    df = df.set_index("row_id")               # row_id flows into fold_assignments

    all_fold_rows, all_assign = [], []
    for size_config in size_configs:
        X, y, nums, cats = build_X_y(df, target, size_config)
        algos = get_algorithms(nums, cats, random_state=seed)

        modes = ["group"] + (["random"] if random_arm else [])
        for mode in modes:
            per_fold, assigns = run_benchmark(
                X, y, groups, algos, target=target, split_mode=mode,
                size_config=size_config,
                n_splits=CONFIG["cv"]["outer_folds"], tune=tune,
                inner_splits=CONFIG["cv"]["inner_folds"], seed=seed)
            all_fold_rows.append(per_fold)
            all_assign.append(assigns)

    return pd.concat(all_fold_rows, ignore_index=True), \
           pd.concat(all_assign, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["fc", "ff", "both"], required=True)
    ap.add_argument("--tune", action="store_true",
                    help="nested inner-loop tuning (M2); off = M1 baseline")
    ap.add_argument("--random-arm", action="store_true",
                    help="also run the plain-KFold arm (optimism gap)")
    ap.add_argument("--size-ablation", action="store_true",
                    help="run FULL and NO_SIZE configs (M2)")
    args = ap.parse_args()

    targets = ["fc", "ff"] if args.target == "both" else [args.target]
    size_configs = ["FULL", "NO_SIZE"] if args.size_ablation else ["FULL"]

    verified = verify_required([V1_FILE], data_dir=DATA_DIR)

    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = Path("runs") / f"{stamp}_{'-'.join(targets)}"
    out_dir.mkdir(parents=True, exist_ok=False)
    print(f"[run] output folder: {out_dir}")

    fold_frames, assign_frames = [], []
    for target in targets:
        pf, fa = run_target(target, tune=args.tune, random_arm=args.random_arm,
                            size_configs=size_configs, verified_hashes=verified)
        fold_frames.append(pf)
        assign_frames.append(fa)

    per_fold = pd.concat(fold_frames, ignore_index=True)
    assignments = pd.concat(assign_frames, ignore_index=True)
    summary = summarise(per_fold)

    per_fold.to_csv(out_dir / "cv_metrics.csv", index=False)
    # fold_assignments.csv = GROUP-mode assignments only (the audit contract).
    # The random arm intentionally splits groups across folds -- including it
    # here would (correctly) fail sanity_checks.py's one-fold-per-group rule.
    (assignments[assignments["split_mode"] == "group"]
     .drop(columns=["split_mode"]).drop_duplicates()
     .to_csv(out_dir / "fold_assignments.csv", index=False))
    summary.to_csv(out_dir / "cv_summary.csv", index=False)

    # M4 file 4: environment snapshot (reproducibility record)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                            capture_output=True, text=True).stdout
    (out_dir / "environment.txt").write_text(
        f"# seed: {CONFIG['seed']}\n# python: {sys.version}\n{freeze}")

    (out_dir / "run_config.json").write_text(json.dumps({
        "timestamp": stamp, "targets": targets, "tune": args.tune,
        "random_arm": args.random_arm, "size_configs": size_configs,
        "config_yaml": CONFIG, "verified_input_hashes": verified,
    }, indent=2))

    n_failed = int((per_fold["status"] == "FAILED").sum())
    print("\n" + "=" * 66)
    print(f"[run] complete -> {out_dir}")
    if n_failed:
        print(f"[run] *** {n_failed} FAILED fold-runs -- see cv_metrics.csv ***")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
