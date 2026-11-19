"""Largest row-by-row differences between two interval runs, per base.

    python -m scripts.r3_compare_runs runs/r3_b3_normalised runs/r3_b3_normalised_nj1
"""

import sys
from pathlib import Path

import pandas as pd

KEY = ["base", "seed", "target", "tier", "row_id"]
COLS = ["y_pred", "lo", "hi", "sigma", "qhat"]


def compare(old, new):
    a = pd.read_csv(Path(old) / "predictions_intervals.csv")
    b = pd.read_csv(Path(new) / "predictions_intervals.csv")
    cols = [c for c in COLS if c in a and c in b]
    both = a[KEY + cols].merge(b[KEY + cols], on=KEY, how="outer", suffixes=("_old", "_new"), indicator=True)
    unmatched = int((both._merge != "both").sum())
    diffs = pd.DataFrame({c: (both[f"{c}_old"] - both[f"{c}_new"]).abs() for c in cols}).assign(base=both.base)
    table = diffs.groupby("base")[cols].max()
    table["rows"] = both.groupby("base").size()
    return table, unmatched


if __name__ == "__main__":
    table, unmatched = compare(*sys.argv[1:3])
    print(table.to_string(float_format=lambda v: f"{v:.1e}"))
    print(f"rows in only one run: {unmatched}")
