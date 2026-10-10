"""Reviewer comment 3: grouping sensitivity check.

Repeats the official benchmark (nested GroupKFold, outer 5 / inner 3, seed 42,
FULL features, tuned) with coarser group keys, so we can see whether
near-duplicate mixtures from the same study were leaking across folds.

  exact  the official 21-column key (rerun here as a reproduction check)
  K1     binder-and-water family: cement, silica fume, fly ash, slag,
         nano-silica, limestone, quartz powder and water only
  K2     the 21 columns rounded (rules in K2_RULES below)

The inner tuning folds use the same key as the outer folds, as in the
official run. Writes to a new folder; the official run is never touched.

    python -m scripts.revision_task1_grouping --out runs/<new_folder> --keys exact,K1
"""

import argparse
import json
import platform
import subprocess
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from scripts.data_prep import load_training, get_groups, build_X_y, COMP_COLS
from scripts.evaluate import run_benchmark, summarise
from scripts.models import get_algorithms

ALGORITHMS = ["CatBoost", "XGBoost", "ExtraTrees"]

K1_COLS = ["cement_kg_m3", "silica_fume_kg_m3", "fly_ash_kg_m3", "slag_kg_m3",
           "nano_silica_kg_m3", "limestone_kg_m3", "quartz_powder_kg_m3",
           "water_kg_m3"]

# K2 rounding steps per column (None = kept exact), as agreed with the
# professor: the same 21-variable key made slightly coarser, with no variable
# allowed to drop out. The table written with the results records these.
K2_RULES = {
    **{c: 10.0 for c in COMP_COLS if c.endswith("_kg_m3")},
    "ps_fiber_pct": 0.5,
    "steel_fiber_pct": 0.5,
    "ps_fiber_len_mm": 1.0,
    "steel_fiber_len_mm": 1.0,
    "steel_fiber_dia_mm": 0.05,
    "ps_fiber_dia_um": 1.0,         # stored in micrometres; 0.05 mm would merge its values
    "max_agg_size_mm": 1.0,
    "cement_strength_mpa": None,
    "cement_type_code": None,
    "cement_class_code": None,
}

K2_BASIS = {
    **{c: "nearest 10 kg/m3" for c in COMP_COLS if c.endswith("_kg_m3")},
    "ps_fiber_pct": "nearest 0.5 %", "steel_fiber_pct": "nearest 0.5 %",
    "ps_fiber_len_mm": "nearest 1 mm", "steel_fiber_len_mm": "nearest 1 mm",
    "steel_fiber_dia_mm": "nearest 0.05 mm",
    "ps_fiber_dia_um": "nearest 1 um (native unit; 0.05 mm = 50 um would merge values)",
    "max_agg_size_mm": "nearest 1 mm",
    "cement_strength_mpa": "exact (category)", "cement_type_code": "exact (category)",
    "cement_class_code": "exact (category)",
}


def _round_half_up(values, step):
    # numpy's round() sends halves to the even neighbour (25 -> 20, 35 -> 40);
    # half-up keeps "nearest 10" meaning what a reader expects.
    return (np.floor(values / step + 0.5) * step).round(6)


def k2_rounding_table(frames):
    """Variable -> rounding step, with distinct values before and after, so
    the methods can state the rule and show no variable dropped out."""
    rows = []
    for col in COMP_COLS:
        step = K2_RULES[col]
        row = {"variable": col, "rounding_step": "exact" if step is None else step,
               "rule": K2_BASIS[col]}
        for target, df in frames.items():
            x = df[col].astype(float)
            xr = x if step is None else _round_half_up(x, step)
            row[f"distinct_exact_{target}"] = int(x.nunique())
            row[f"distinct_rounded_{target}"] = int(xr.nunique())
        rows.append(row)
    table = pd.DataFrame(rows)
    dropped = table[[c for c in table if c.startswith("distinct_rounded")]].eq(1).any(axis=1)
    table["drops_out"] = dropped & table[[c for c in table if c.startswith("distinct_exact")]].gt(1).any(axis=1)
    return table


def group_ids(df, target, key):
    if key == "exact":
        return get_groups(df, target).to_numpy()   # also asserts 199 / 137
    if key == "K1":
        cols = K1_COLS
        frame = df[cols]
    elif key == "K2":
        assert set(K2_RULES) == set(COMP_COLS), "K2 rules must cover all 21 columns"
        frame = df[COMP_COLS].copy()
        for col, step in K2_RULES.items():
            if step is not None:
                frame[col] = _round_half_up(frame[col].astype(float), step)
        cols = COMP_COLS
    else:
        raise ValueError(f"unknown key {key!r}")
    if frame.isna().any().any():
        raise ValueError(f"{key}: NaN in grouping columns; stopping rather than guessing")
    return frame.groupby(cols, sort=False).ngroup().to_numpy()


def check_environment(official_dir, out_dir):
    """Record package versions and stop if scikit-learn differs from the
    official run: GroupKFold assigns groups to folds differently across
    versions, which would change the folds and make the comparison invalid."""
    import sklearn
    lines = [f"python: {platform.python_version()}", f"platform: {platform.platform()}"]
    for mod in ("sklearn", "numpy", "pandas", "catboost", "xgboost", "mapie"):
        try:
            lines.append(f"{mod}: {__import__(mod).__version__}")
        except Exception:
            lines.append(f"{mod}: not installed")
    (Path(out_dir) / "environment.txt").write_text("\n".join(lines) + "\n")

    env = Path(official_dir) / "environment.txt"
    if env.exists():
        official = next((l.split("==")[1].strip() for l in env.read_text().splitlines()
                         if l.lower().startswith("scikit-learn==")), None)
        if official and official != sklearn.__version__:
            raise RuntimeError(f"scikit-learn {sklearn.__version__} is installed but the "
                               f"official run used {official}; fold assignments would "
                               f"differ. Activate the rpc_ml_2026 environment.")


def git_state():
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"],
                                    capture_output=True, text=True).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except Exception as e:
        return {"error": str(e)}


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--keys", default="exact,K1,K2")
    ap.add_argument("--official", default="runs/2026-07-31_142807_fc-ff")
    ap.add_argument("--algorithms", default=",".join(ALGORITHMS))
    args = ap.parse_args()

    config = yaml.safe_load(open("config.yaml"))
    seed = config["seed"]
    keys = [k.strip() for k in args.keys.split(",")]
    wanted = [a.strip() for a in args.algorithms.split(",")]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)   # never write into an existing folder
    check_environment(args.official, out)

    per_fold_all, assign_all, counts = [], [], []
    for target in ("fc", "ff"):
        df = load_training(target, verify=False)
        for key in keys:
            groups = group_ids(df, target, key)
            sizes = pd.Series(groups).value_counts()
            counts.append({"target": target, "key": key,
                           "n_groups": int(sizes.size),
                           "largest_group": int(sizes.max()),
                           "n_rows": len(df)})
            print(f"\n[{target}] key={key}: {sizes.size} groups "
                  f"(largest {sizes.max()} rows)")

            X, y, nums, cats = build_X_y(df.set_index("row_id"), target, "FULL")
            available = get_algorithms(nums, cats, random_state=seed)
            missing = [a for a in wanted if a not in available]
            if missing:
                raise RuntimeError(f"algorithm(s) not installed: {missing}")
            algos = {a: available[a] for a in wanted}

            per_fold, assigns = run_benchmark(
                X, y, groups, algos, target=target, split_mode="group",
                size_config="FULL", n_splits=config["cv"]["outer_folds"],
                tune=True, inner_splits=config["cv"]["inner_folds"], seed=seed,
                numeric_cols=nums, categorical_cols=cats, include_stacking=False)
            per_fold["group_key"] = key
            assigns["group_key"] = key
            per_fold_all.append(per_fold)
            assign_all.append(assigns)

    per_fold = pd.concat(per_fold_all, ignore_index=True)
    per_fold.to_csv(out / "cv_metrics.csv", index=False)
    pd.concat(assign_all, ignore_index=True).to_csv(out / "fold_assignments.csv", index=False)
    counts = pd.DataFrame(counts)
    counts.to_csv(out / "group_counts.csv", index=False)

    summaries = []
    for key, g in per_fold.groupby("group_key"):
        s = summarise(g.drop(columns="group_key"))
        s["group_key"] = key
        summaries.append(s)
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(out / "cv_summary.csv", index=False)

    # Side-by-side table: one row per target x algorithm, one block per key.
    table = summary.merge(counts[["target", "key", "n_groups"]],
                          left_on=["target", "group_key"], right_on=["target", "key"])
    for m in ("R2", "RMSE", "MAE"):
        table[m] = table.apply(lambda r: f"{r[m + '_mean']:.3f} ± {r[m + '_sd']:.3f}", axis=1)
    side = table.pivot_table(index=["target", "algorithm"], columns="group_key",
                             values=["n_groups", "R2", "RMSE", "MAE"], aggfunc="first")
    side = side.reindex(columns=keys, level=1)
    side.to_csv(out / "grouping_sensitivity_side_by_side.csv")

    # Reproduction check: the exact-key rerun against the official numbers.
    official = Path(args.official) / "cv_summary.csv"
    if "exact" in keys and official.exists():
        off = pd.read_csv(official)
        off = off[(off.split_mode == "group") & (off.size_config == "full")
                  & off.algorithm.isin(wanted)][["target", "algorithm", "R2_mean", "RMSE_mean"]]
        ours = summary[summary.group_key == "exact"][["target", "algorithm", "R2_mean", "RMSE_mean"]]
        check = ours.merge(off, on=["target", "algorithm"], suffixes=("_rerun", "_official"))
        check["R2_diff"] = check.R2_mean_rerun - check.R2_mean_official
        check.to_csv(out / "reproduction_check_exact_key.csv", index=False)
        print("\nReproduction check (exact key vs official run):")
        print(check.round(6).to_string(index=False))

    if "K2" in keys:
        frames = {t: load_training(t, verify=False) for t in ("fc", "ff")}
        k2_table = k2_rounding_table(frames)
        k2_table.to_csv(out / "K2_rounding_table.csv", index=False)
        print("\nK2 rounding table:")
        print(k2_table.to_string(index=False))
        if k2_table.drops_out.any():
            print("WARNING: a variable collapsed to a single value under K2")

    run_config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "purpose": "Reviewer comment 3: grouping sensitivity",
        "seed": seed, "outer_folds": config["cv"]["outer_folds"],
        "inner_folds": config["cv"]["inner_folds"], "tuned": True,
        "features": "FULL", "algorithms": wanted, "keys": keys,
        "K1_columns": K1_COLS,
        "K2_rounding": {k: v for k, v in K2_RULES.items()},
        "K2_rounding_method": "round half up",
        "inner_folds_use_same_key": True,
        "git": git_state(),
        "python": platform.python_version(),
    }
    (out / "run_config.json").write_text(json.dumps(run_config, indent=2))

    print("\nGroup counts:")
    print(counts.to_string(index=False))
    print("\nSide by side:")
    print(side.to_string())
    print(f"\nWrote outputs to {out}/")


if __name__ == "__main__":
    main()
