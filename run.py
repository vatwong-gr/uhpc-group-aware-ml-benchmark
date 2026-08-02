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


def git_provenance():
    """
    Capture the exact code state that produced a run, so every results
    folder self-identifies its source commit (traceability requirement,
    review 2026-07-21).

    Returns a dict with:
      commit    - full 40-char HEAD hash, or None if not a git repo
      dirty     - True if the working tree has uncommitted changes at run
                  time (means the commit hash alone does NOT fully describe
                  the code that ran -- reported honestly rather than hidden)
      branch    - current branch name
    A dirty=True run is a warning sign: commit before reporting the numbers.
    """
    def _git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True)

    head = _git("rev-parse", "HEAD")
    if head.returncode != 0:
        return {"commit": None, "dirty": None, "branch": None,
                "note": "not a git repository"}
    commit = head.stdout.strip()
    # porcelain output is empty exactly when the tree is clean
    # Dirty = uncommitted SOURCE changes. We exclude the runs/ folder, since
    # running the pipeline necessarily creates output there and that should
    # not, by itself, flag the code as unreproducible. Result files are still
    # committed separately as deliverables -- this only governs the warning.
    status = _git("status", "--porcelain", "--", ".", ":(exclude)runs")
    dirty = bool(status.stdout.strip())
    branch = _git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    return {"commit": commit, "dirty": dirty, "branch": branch}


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
                inner_splits=CONFIG["cv"]["inner_folds"], seed=seed,
                numeric_cols=nums, categorical_cols=cats,
                include_stacking=True)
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
    ap.add_argument("--conformal", action="store_true",
                    help="after the benchmark, refit the best group/full model "
                         "per target and export split-conformal tier intervals "
                         "-> predictions_intervals.csv (M3/M4)")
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

    # ---- M3/M4: conformal tier predictions ---------------------------------
    if args.conformal:
        from scripts.data_prep import load_training
        from scripts.models import make_model_factory
        from scripts.predict_tiers import predict_all_tiers, headline_coverage

        interval_frames = []
        chosen = {}
        for target in targets:
            # Pick the best model by honest group/full RMSE, excluding Stack
            # (its per-fold CV construction isn't a single refit-able factory;
            # we export intervals on the best single algorithm and record it).
            grp = summary[(summary.target == target) &
                          (summary.split_mode == "group") &
                          (summary.size_config == "full") &
                          (summary.algorithm != "Stack")]
            best_algo = grp.sort_values("RMSE_mean").iloc[0]["algorithm"]
            chosen[target] = best_algo
            print(f"[run] conformal: {target} best single model = {best_algo}")

            df_train = load_training(target, verify=False)
            factory = make_model_factory(best_algo, random_state=CONFIG["seed"])
            preds = predict_all_tiers(
                factory, df_train, target,
                alpha=CONFIG["conformal"]["alpha"],
                calib_size=CONFIG["conformal"]["calib_size"],
                seed=CONFIG["seed"], mondrian=True,
                fa_edges=tuple(CONFIG["conformal"].get("fa_edges", (15.0, 30.0))))
            interval_frames.append(preds)

        intervals = pd.concat(interval_frames, ignore_index=True)
        intervals.to_csv(out_dir / "predictions_intervals.csv", index=False)
        cov = headline_coverage(intervals)
        cov.to_csv(out_dir / "coverage_summary.csv", index=False)
        (out_dir / "conformal_models.json").write_text(json.dumps(chosen, indent=2))
        print(f"[run] conformal: wrote predictions_intervals.csv "
              f"({len(intervals)} rows) + coverage_summary.csv")
        print(cov.to_string(index=False))

        # ---- M4 data outputs that figures depend on (run BEFORE figures) ---
        # SHAP importance CSVs (feed the F-SHAP 2-panel figure)
        try:
            from scripts.shap_analysis import run_shap
            for target in targets:
                run_shap(out_dir, target, chosen[target], seed=CONFIG["seed"])
            print(f"[run] SHAP: importance CSVs + plots written")
        except Exception as e:
            print(f"[run] SHAP step failed (non-fatal): {type(e).__name__}: {e}")

        # MOR-55 sensitivity CSV (feeds F-SENS-MOR); ff only, needs Tier B-FS
        try:
            if "ff" in targets:
                from scripts.sensitivity_mor import build_sensitivity_mor
                smor = build_sensitivity_mor(out_dir)
                print(f"[run] MOR sensitivity -> sensitivity_mor55.csv "
                      f"({len(smor)} groups)")
        except Exception as e:
            print(f"[run] MOR sensitivity step failed (non-fatal): "
                  f"{type(e).__name__}: {e}")

        # ---- M4 figures (vector PDF) + simplified Excel (from the CSVs) -----
        try:
            from scripts.visualize import generate_all
            figs = generate_all(out_dir, targets=tuple(targets))
            print(f"[run] figures: {len(figs)} vector PDFs -> {out_dir/'figures'}")
        except Exception as e:
            print(f"[run] figures step failed (non-fatal): {type(e).__name__}: {e}")

        try:
            from scripts.build_excel_summary import build as build_xlsx
            xp = build_xlsx(out_dir)
            print(f"[run] Excel summary -> {xp}")
        except Exception as e:
            print(f"[run] Excel step failed (non-fatal): {type(e).__name__}: {e}")

    # M4 file 4: environment snapshot (reproducibility record)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                            capture_output=True, text=True).stdout
    (out_dir / "environment.txt").write_text(
        f"# seed: {CONFIG['seed']}\n# python: {sys.version}\n{freeze}")

    prov = git_provenance()
    (out_dir / "run_config.json").write_text(json.dumps({
        "timestamp": stamp, "targets": targets, "tune": args.tune,
        "random_arm": args.random_arm, "size_configs": size_configs,
        "git": prov,
        "config_yaml": CONFIG, "verified_input_hashes": verified,
    }, indent=2))

    n_failed = int((per_fold["status"] == "FAILED").sum())
    print("\n" + "=" * 66)
    print(f"[run] complete -> {out_dir}")
    if prov.get("commit"):
        flag = "  *** WORKING TREE DIRTY -- commit before reporting ***" \
               if prov.get("dirty") else ""
        print(f"[run] source commit: {prov['commit'][:12]} "
              f"({prov.get('branch')}){flag}")
    if n_failed:
        print(f"[run] *** {n_failed} FAILED fold-runs -- see cv_metrics.csv ***")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
