"""Run r2_part5_3: in-domain CV of the 12-variable (COMMON12) model.

The external tiers B and B-FS use the COMMON12 model, so their coverage is
compared with this in-domain reference rather than with the 24-input CV tier.
CatBoost is tuned as in r2_part4 (inner GroupKFold 3 on the 75 % proper-training
part of each outer GroupKFold fold), with the final grid of r2_part4.

    python -m scripts.run_r2_part5_3 --out runs/r2_part5_3
"""

import argparse
import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from scripts import data_prep as dp
from scripts import models as M
from scripts import r2_conformal as RC
from scripts import r2_tiers as T
from scripts.r2_final_grids import PART4_DIR, load_final_grids
from scripts.r2_inputs import model_inputs
from scripts.revision_provenance import record_environment, require_clean
from scripts.run_r2_part4 import SEED, TARGETS

BASE = "CatBoost"
TIER = "CV_indomain_COMMON12"


def metrics(rows):
    """Per-fold mean and SD (ddof 1, as config.yaml) and pooled R2 / RMSE / MAE,
    plus coverage and mean width, for one set of CV-tier rows."""
    per_fold = rows.groupby("outer_fold").apply(lambda g: pd.Series({
        "R2": r2_score(g.y_true, g.y_pred),
        "RMSE": np.sqrt(mean_squared_error(g.y_true, g.y_pred)),
        "MAE": mean_absolute_error(g.y_true, g.y_pred)}))
    covered = int(((rows.y_true >= rows.lo) & (rows.y_true <= rows.hi)).sum())
    return {"n": len(rows), "covered": covered, "coverage": covered / len(rows),
            "mean_width": float((rows.hi - rows.lo).mean()),
            "R2_fold_mean": per_fold.R2.mean(), "R2_fold_sd": per_fold.R2.std(ddof=1),
            "RMSE_fold_mean": per_fold.RMSE.mean(), "RMSE_fold_sd": per_fold.RMSE.std(ddof=1),
            "MAE_fold_mean": per_fold.MAE.mean(),
            "R2_pooled": r2_score(rows.y_true, rows.y_pred),
            "RMSE_pooled": float(np.sqrt(mean_squared_error(rows.y_true, rows.y_pred))),
            "MAE_pooled": mean_absolute_error(rows.y_true, rows.y_pred)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--part4", default=str(PART4_DIR))
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    git = require_clean(args.allow_dirty)
    grids, grids_source = load_final_grids(args.part4)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    record_environment(out)
    started = time.time()

    mats = model_inputs()
    base = lambda num, cat: M.get_algorithms(num, cat, random_state=SEED, grids={BASE: grids[BASE]})[BASE]
    rows, fits, summary = [], [], []
    for target in TARGETS:
        X, y, groups, ids = T.training(mats, target, "COMMON12")
        pipe, space = T.base_for(base, X)
        r, f = RC.cv_tier(pipe, space, X, y, groups, ids, target=target)
        r["tier"] = TIER
        rows.append(r)
        fits += [{"target": target, "model": "CV_COMMON12", **x} for x in f]
        summary.append({"target": target, "tier": TIER, "features": "COMMON12 (12)", **metrics(r)})
        print(f"[5.3] {target} done")
    rows = pd.concat(rows, ignore_index=True)

    # The 24-input CV tier of r2_part4, summarised the same way, as the reference next to it
    p4 = pd.read_csv(Path(args.part4) / "predictions_intervals.csv")
    for target in TARGETS:
        ref = p4[(p4.target == target) & (p4.tier == "CV_indomain")]
        summary.append({"target": target, "tier": "CV_indomain (Part 4)", "features": "FULL (24)", **metrics(ref)})
    summary = pd.DataFrame(summary)

    rows.to_csv(out / "predictions_intervals.csv", index=False)
    pd.DataFrame(fits).to_csv(out / "conformal_fits.csv", index=False)
    summary.to_csv(out / "coverage_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))

    c6_path = dp.DATA_DIR / dp.C6_FILE
    run_config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "purpose": "R2 Part 5.3: in-domain CV tier of the COMMON12 model (reference for Tiers B and B-FS)",
        "base": BASE, "features": dp.FEATURE_CONFIGS["COMMON12"],
        "grid": {k: list(v) for k, v in grids[BASE].items()}, "grids_source": grids_source,
        "conformal": {"tuning": "inner GroupKFold(3) on the 75 % proper-training part of each outer fold",
                      "outer": "GroupKFold(5)", "mondrian": False, "alpha": RC.ALPHA},
        "metrics": "per-fold mean and SD (ddof 1) and pooled over all out-of-fold rows",
        "reference": "Part 4 CV_indomain (FULL), summarised with the same function",
        "corrections": {"C0_C1_C4_C5": "load time (data_prep.R2_CORRECTIONS = %s)" % dp.R2_CORRECTIONS,
                        "C6": {"file": dp.C6_FILE, "sha256": hashlib.sha256(c6_path.read_bytes()).hexdigest()}},
        "seed": SEED, "cpu_threads": os.cpu_count(),
        "minutes_total": round((time.time() - started) / 60, 1),
        "git": git,
    }
    (out / "run_config.json").write_text(json.dumps(run_config, indent=2, default=str))
    print(f"\n[5.3] done in {run_config['minutes_total']} min -> {out}/")


if __name__ == "__main__":
    main()
