"""R3 B2 (review point 9): MLP with the alpha grid extended upward.

Only MLP is rerun, in the repeated benchmark of R2 Part 5.4: seeds 42-51, grouped
and random arms with the same seed, FULL, fc and ff. The grid is Part 4's MLP
grid with alpha = {1e-4 ... 100}; nothing else changes. The folds must equal
runs/r2_part5_4/fold_assignments.csv row for row, checked after seed 42 and at
the end.

    python -m scripts.run_r3_b2_mlp --out runs/r3_b2_mlp
"""

import argparse
import ast
import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from scripts import data_prep as dp
from scripts import models as M
from scripts.evaluate import run_benchmark, summarise
from scripts.r2_final_grids import PART4_DIR, load_final_grids
from scripts.r3_common import PROTOCOL, SEEDS, run_info, same_folds
from scripts.revision_provenance import record_environment, require_clean
from scripts.run_r2_part4 import INNER, OUTER, SEED, TARGETS
from scripts.run_r2_part5_4 import SPLIT_MODES, gap_table

R2_RUN = Path("runs/r2_part5_4")
ALPHA = "model__regressor__alpha"
ALPHA_GRID = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
S8 = {"model__regressor__hidden_layer_sizes": [(64,), (128,), (64, 64), (128, 64)],
      "model__regressor__learning_rate_init": [0.001, 0.01]}
TOP, LIMIT_FOLDS = 100.0, 3


def mlp_grid(part4_dir):
    grid, source = load_final_grids(part4_dir)
    grid = dict(grid["MLP"])
    assert {k: v for k, v in grid.items() if k != ALPHA} == S8, "MLP grid differs from Table S8"
    grid[ALPHA] = ALPHA_GRID
    return grid, source


def run_seed(frames, seed, grid, preds):
    metrics, assigns, times = [], [], []
    for target in TARGETS:
        df = frames[target]
        groups = dp.get_groups(df, target).to_numpy()
        X, y, num, cat = dp.build_X_y(df.set_index("row_id"), target, "FULL")
        mlp = M.get_algorithms(num, cat, random_state=SEED, grids={"MLP": grid})["MLP"]
        for mode in SPLIT_MODES:
            start, before = time.time(), len(preds)
            per_fold, fa = run_benchmark(
                X, y, groups, {"MLP": mlp}, target=target, split_mode=mode, size_config="FULL",
                n_splits=OUTER, tune=True, inner_splits=INNER, seed=seed,
                numeric_cols=num, categorical_cols=cat, predictions_out=preds, group_shuffle=True)
            for p in preds[before:]:
                p["seed"] = seed
            times.append({"seed": seed, "target": target, "split_mode": mode, "algorithm": "MLP",
                          "seconds": round(time.time() - start, 1)})
            metrics.append(per_fold.assign(seed=seed))
            assigns.append(fa.assign(seed=seed))
    return metrics, assigns, times


def alpha_tables(metrics):
    picked = metrics.assign(alpha=metrics.best_params.map(lambda s: ast.literal_eval(s)[ALPHA]))
    counts = (picked.groupby(["target", "split_mode", "alpha"]).size()
              .unstack(["target", "split_mode"]).reindex(ALPHA_GRID).fillna(0).astype(int)
              .stack(["target", "split_mode"]).rename("folds").reset_index())
    top = (picked.assign(at_top=picked.alpha == TOP)
           .groupby(["seed", "target", "split_mode"]).at_top.sum().rename("folds_at_100").reset_index())
    top["limit_met"] = top.folds_at_100 >= LIMIT_FOLDS
    return counts, top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--part4", default=str(PART4_DIR))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    git = require_clean(args.allow_dirty)
    grid, grid_source = mlp_grid(args.part4)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    record_environment(out)
    started = time.time()

    frames = {t: dp.load_training(t) for t in TARGETS}
    metrics, assigns, times, preds = [], [], [], []
    for seed in args.seeds:
        t0 = time.time()
        m, a, t = run_seed(frames, seed, grid, preds)
        metrics += m; assigns += a; times += t
        folds = pd.concat(assigns, ignore_index=True).drop_duplicates()
        n, bad = same_folds(folds, R2_RUN / "fold_assignments.csv", folds.seed.unique())
        print(f"[B2] seed {seed}: {(time.time() - t0) / 60:.1f} min, folds vs R2: {bad} of {n} rows differ")
        assert bad == 0, "fold assignments differ from runs/r2_part5_4; stopping"

        all_m = pd.concat(metrics, ignore_index=True)
        all_m.to_csv(out / "cv_metrics.csv", index=False)
        folds.to_csv(out / "fold_assignments.csv", index=False)
        pd.DataFrame(preds).to_csv(out / "cv_predictions.csv", index=False)
        pd.DataFrame(times).to_csv(out / "timings.csv", index=False)

    pd.concat([summarise(all_m[all_m.seed == s]).assign(seed=s) for s in all_m.seed.unique()],
              ignore_index=True).to_csv(out / "cv_summary_by_seed.csv", index=False)
    gaps, over = gap_table(all_m)
    gaps.to_csv(out / "optimism_gap_by_seed.csv", index=False)
    over.to_csv(out / "optimism_gap_over_repeats.csv", index=False)

    r2_gap = pd.read_csv(R2_RUN / "optimism_gap_by_seed.csv").query("algorithm == 'MLP' and seed in @args.seeds")
    r2_gap = r2_gap.groupby("target").gap.agg(["mean", "std"]).reset_index()
    r2_r2 = pd.read_csv(R2_RUN / "cv_metrics.csv").query("algorithm == 'MLP' and seed in @args.seeds")
    compare = (all_m.groupby(["target", "split_mode"]).R2.mean().rename("R2_mean_B2").reset_index()
               .merge(r2_r2.groupby(["target", "split_mode"]).R2.mean().rename("R2_mean_R2").reset_index()))
    compare.to_csv(out / "compare_with_r2.csv", index=False)

    counts, top = alpha_tables(all_m)
    counts.to_csv(out / "alpha_selection_counts.csv", index=False)
    top.to_csv(out / "alpha_100_per_repeat.csv", index=False)
    limitation = bool(top.limit_met.any())

    print(over.round(3).to_string(index=False))
    print(r2_gap[["target", "mean", "std"]].round(3).to_string(index=False), "(R2 gap)")
    print(compare.round(3).to_string(index=False))
    print(counts.pivot_table(index="alpha", columns=["target", "split_mode"], values="folds", aggfunc="sum")
          .to_string())
    print(f"[B2] alpha = 100 in >= {LIMIT_FOLDS} of 5 folds in any repeat and arm: {limitation}")

    run_config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "purpose": "R3 B2: MLP with the alpha grid extended upward (review point 9)",
        "protocol": PROTOCOL, "seeds": args.seeds, "targets": list(TARGETS),
        "outer": {"group": f"GroupKFold({OUTER}, shuffle=True, random_state=seed)",
                  "random": f"KFold({OUTER}, shuffle=True, random_state=seed)"},
        "inner": {"group": f"GroupKFold({INNER})", "random": f"KFold({INNER}, shuffle=True, random_state=seed)"},
        "model_random_state": SEED, "features": "FULL",
        "grid": {k: [list(x) if isinstance(x, tuple) else x for x in v] for k, v in grid.items()},
        "grid_base": grid_source,
        "fold_check": {"reference": str(R2_RUN / "fold_assignments.csv"), "rows_differing": 0},
        "limitation_rule": f"alpha = {TOP} chosen in >= {LIMIT_FOLDS} of 5 folds of a repeat, counted per arm; "
                           "met if either arm meets it (clarification 1, 17 Nov)",
        "limitation_met": limitation,
        "run": run_info("cpu"),
        "minutes_total": round((time.time() - started) / 60, 1),
        "git": git,
    }
    (out / "run_config.json").write_text(json.dumps(run_config, indent=2, default=str))
    print(f"[B2] done in {run_config['minutes_total']} min -> {out}/")


if __name__ == "__main__":
    main()
