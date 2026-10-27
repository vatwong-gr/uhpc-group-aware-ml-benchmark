"""
sensitivity_mor.py  (M4 supplementary -- MOR-55 vs all-rows sensitivity)
------------------------------------------------------------------------
Supplementary robustness check requested in the Q12 checklist (F-SENS-MOR,
Supplementary S5): does the flexural (ff) model behave differently on the
55 rows whose flexural value was measured by the strict Modulus-of-Rupture
(MOR) standard, versus all Tier B-FS records (290 after C4/C5) (which mix MOR with the
looser 'peak' readings)?

This reads the committed ff Tier B-FS predictions and joins the Malik
`ff_source` flag (MOR vs peak) by row_id, then computes metrics + coverage
for two groups: MOR-only (n=55) and all (every Tier B-FS row). Writes
`sensitivity_mor55.csv` into the run folder. No model is retrained -- this is
a pure re-slicing of existing predictions, so it is reproducible from the
run folder alone.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Allow running either as a module (python -m scripts.sensitivity_mor) or as a
# standalone script (python scripts/sensitivity_mor.py) from the repo root:
# ensure the repo root is on sys.path so `scripts.*` imports resolve.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.data_prep import load_tier_bfs


def _metrics_and_coverage(g):
    yt = g["y_true"].to_numpy(float); yp = g["y_pred"].to_numpy(float)
    err = yp - yt
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2)); ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    cov = float(((g["y_true"] >= g["lo"]) & (g["y_true"] <= g["hi"])).mean())
    width = float((g["hi"] - g["lo"]).mean())
    return dict(n=len(g), rmse=round(rmse, 3), mae=round(mae, 3),
                r2=round(r2, 4), coverage=round(cov, 4),
                mean_width=round(width, 3))


def build_sensitivity_mor(run_dir):
    """
    Generate sensitivity_mor55.csv in run_dir. Returns the DataFrame.
    Groups: 'MOR_only' (ff_source == MOR), 'peak_only', and 'all' (every
    Tier B-FS row; 290 after the R2 corrections C4 and C5).
    """
    run_dir = Path(run_dir)
    preds = pd.read_csv(run_dir / "predictions_intervals.csv")
    bfs = preds[(preds.target == "ff") & (preds.tier == "TierBFS_Malik")].copy()
    bfs = bfs.dropna(subset=["y_true"])

    # join ff_source by row_id (loader rebuilds the same unique row_id)
    malik = load_tier_bfs(verify=False)[["row_id", "ff_source", "final_role"]]
    bfs = bfs.merge(malik, on="row_id", how="left", suffixes=("", "_malik"))
    src_col = "ff_source" if "ff_source" in bfs.columns else "ff_source_malik"

    rows = []
    # full set (every Tier B-FS row with a measured value)
    r = _metrics_and_coverage(bfs); r["group"] = "all"; rows.append(r)
    # MOR-only
    mor = bfs[bfs[src_col] == "MOR"]
    if len(mor):
        r = _metrics_and_coverage(mor); r["group"] = "MOR_only"; rows.append(r)
    # peak-only (the complement, for context)
    peak = bfs[bfs[src_col] == "peak"]
    if len(peak):
        r = _metrics_and_coverage(peak); r["group"] = "peak_only"; rows.append(r)

    out = pd.DataFrame(rows)[["group", "n", "rmse", "mae", "r2",
                              "coverage", "mean_width"]]
    out.to_csv(run_dir / "sensitivity_mor55.csv", index=False)
    return out


if __name__ == "__main__":
    import sys
    print(build_sensitivity_mor(sys.argv[1] if len(sys.argv) > 1 else ".").to_string(index=False))
