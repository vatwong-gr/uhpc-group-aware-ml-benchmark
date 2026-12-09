"""Tier B-FS records that still share a prediction after the fibre fix (C0).

Reads the committed per-record predictions of runs/r2_part4 and runs/r2_part5_2; no model is fitted.
For each group of records with the same prediction it records whether their
COMMON12 inputs are identical (then the same prediction is expected) and, if not,
which inputs differ and whether those values all lie beyond the V1 flexural
training range, where tree models cannot tell them apart.

    python -m scripts.r2_6f_shared_predictions --out runs/r2_6f_shared_predictions
"""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from scripts import data_prep as dp
from scripts.revision_provenance import require_clean

SETUPS = {
    "CatBoost tuned (Part 4)": "runs/r2_part4",
    "XGBoost tuned (5.2)": "runs/r2_part5_2/XGBoost",
    "ExtraTrees tuned (5.2)": "runs/r2_part5_2/ExtraTrees",
    "CatBoost R1 defaults (5.2)": "runs/r2_part5_2/CatBoost_R1default",
}
DECIMALS = 9        # predictions equal to 9 decimals count as shared


def beyond(values, low, high):
    return bool(((values < low) | (values > high)).all())


def shared_groups(intervals, inputs, v1):
    """One row per Tier B-FS record that shares its prediction with another record."""
    m = intervals[intervals.tier == "TierBFS_Malik"].copy()
    m["y_pred_key"] = m.y_pred.round(DECIMALS)
    m["n_sharing"] = m.groupby("y_pred_key").row_id.transform("size")
    rows = []
    for _, g in m[m.n_sharing > 1].groupby("y_pred_key"):
        x = inputs.loc[g.row_id]
        differ = [c for c in x.columns if x[c].nunique() > 1]
        out_of_range = [c for c in differ if beyond(x[c], v1.loc["min", c], v1.loc["max", c])]
        for r in g.itertuples():
            rows.append({"row_id": r.row_id, "final_role": r.final_role, "ff_source": r.ff_source,
                         "y_true": r.y_true, "y_pred": r.y_pred, "n_sharing": r.n_sharing,
                         "inputs_identical": not differ, "inputs_that_differ": ";".join(differ),
                         "differing_inputs_beyond_v1_range": ";".join(out_of_range)})
    return pd.DataFrame(rows)


def summary(rows, setup):
    # same rounded key as shared_groups(), so tie noise cannot split a group
    groups = rows.groupby(rows.y_pred.round(DECIMALS)).agg(n=("row_id", "size"), identical=("inputs_identical", "first"),
                                        beyond=("differing_inputs_beyond_v1_range", "first"))
    differ = groups[~groups.identical]
    return {"setup": setup, "records_sharing": len(rows), "groups": len(groups),
            "identical_inputs_groups": int(groups.identical.sum()),
            "identical_inputs_records": int(groups[groups.identical].n.sum()),
            "different_inputs_groups": len(differ), "different_inputs_records": int(differ.n.sum()),
            "different_inputs_explained_by_beyond_range": int((differ.beyond != "").sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/r2_6f_shared_predictions")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    git = require_clean(args.allow_dirty)
    common12 = dp.FEATURE_CONFIGS["COMMON12"]
    inputs = dp.load_tier_bfs().set_index("row_id")[common12]
    v1 = dp.load_training("ff")[common12].agg(["min", "max"])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    all_rows, summaries, sources = [], [], {}
    for setup, folder in SETUPS.items():
        path = Path(folder) / "predictions_intervals.csv"
        rows = shared_groups(pd.read_csv(path), inputs, v1)
        all_rows.append(rows.assign(setup=setup))
        summaries.append(summary(rows, setup))
        sources[setup] = {"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    table = pd.concat(all_rows, ignore_index=True)
    table = table[["setup"] + [c for c in table.columns if c != "setup"]]
    table.sort_values(["setup", "n_sharing", "y_pred"], ascending=[True, False, True]).to_csv(
        out / "shared_predictions.csv", index=False)
    summaries = pd.DataFrame(summaries)
    summaries.to_csv(out / "summary.csv", index=False)
    (out / "run_config.json").write_text(json.dumps({
        "created": datetime.now().isoformat(timespec="seconds"),
        "purpose": "R2 6f: Tier B-FS records that still share a prediction after C0",
        "rule": f"predictions equal to {DECIMALS} decimals; inputs compared on COMMON12; "
                "'beyond V1 range' = every value of the differing input lies outside the V1 ff min-max",
        "v1_ff_range": v1.round(6).to_dict(), "sources": sources, "git": git,
    }, indent=2, default=str))
    print(summaries.to_string(index=False))
    print(f"\nWritten to {out}/")


if __name__ == "__main__":
    main()
