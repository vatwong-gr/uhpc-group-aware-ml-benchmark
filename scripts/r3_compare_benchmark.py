"""Largest differences between two benchmark runs over the seeds they share:
y_pred row by row, and R2 / RMSE / MAE fold by fold.

    python -m scripts.r3_compare_benchmark runs/r3_b4_tabpfn runs/r3_b4_tabpfn_repeat42
"""

import sys
from pathlib import Path

import pandas as pd

ROW_KEY = ["seed", "target", "split_mode", "algorithm", "outer_fold", "row_id"]
FOLD_KEY = ["seed", "target", "split_mode", "algorithm", "outer_fold"]
METRICS = ["R2", "RMSE", "MAE"]


def shared(old, new, name, key):
    a, b = pd.read_csv(Path(old) / name), pd.read_csv(Path(new) / name)
    seeds = set(a.seed) & set(b.seed)
    a, b = a[a.seed.isin(seeds)], b[b.seed.isin(seeds)]
    both = a.merge(b, on=key, how="outer", suffixes=("_old", "_new"), indicator=True)
    return both, int((both._merge != "both").sum()), sorted(seeds)


def compare(old, new):
    rows, rows_missing, seeds = shared(old, new, "cv_predictions.csv", ROW_KEY)
    folds, folds_missing, _ = shared(old, new, "cv_metrics.csv", FOLD_KEY)
    rows["y_pred"] = (rows.y_pred_old - rows.y_pred_new).abs()
    for m in METRICS:
        folds[m] = (folds[f"{m}_old"] - folds[f"{m}_new"]).abs()
    table = (rows.groupby(["target", "split_mode"]).agg(rows=("y_pred", "size"), y_pred=("y_pred", "max"))
             .join(folds.groupby(["target", "split_mode"]).agg(folds=("R2", "size"), **{m: (m, "max") for m in METRICS})))
    return table, seeds, rows_missing, folds_missing


if __name__ == "__main__":
    table, seeds, rows_missing, folds_missing = compare(*sys.argv[1:3])
    print(f"seeds compared: {seeds}")
    print(table.to_string(float_format=lambda v: f"{v:.1e}"))
    print(f"largest |y_pred| difference {table.y_pred.max():.1e}, largest |R2| difference {table.R2.max():.1e}")
    print(f"rows in only one run: {rows_missing}, folds in only one run: {folds_missing}")
