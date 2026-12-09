"""Run r2_part5_2: conformal with other base models.

1. XGBoost and ExtraTrees as the base model: every tier, the final grids of r2_part4,
   tuned on the 75 % proper-training part only (the conformal code of r2_part4).
2. CatBoost with library defaults through the unchanged code of the first version (predict_tiers.py,
   Mondrian on, as run.py ran it for runs/2026-07-31_142807_fc-ff) on the corrected data. Next to r2_part4
   it separates the effect of the data corrections from the effect of the new
   conformal set-up.

    python -m scripts.run_r2_part5_2 --out runs/r2_part5_2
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
from scripts import r2_tiers as T
from scripts.models import make_model_factory
from scripts.predict_tiers import predict_all_tiers
from scripts.r2_final_grids import PART4_DIR, load_final_grids
from scripts.revision_provenance import record_environment, require_clean
from scripts.run_r2_part4 import CONFIG, SEED, TARGETS, conformal

TUNED_BASES = ("XGBoost", "ExtraTrees")


def r1_default(base):
    """The path of the first version on the corrected data: library defaults, Mondrian fly-ash bands."""
    conf = CONFIG["conformal"]
    frames = []
    for target in TARGETS:
        frames.append(predict_all_tiers(
            make_model_factory(base, random_state=SEED), dp.load_training(target), target,
            alpha=conf["alpha"], calib_size=conf["calib_size"], seed=SEED, mondrian=True,
            fa_edges=tuple(conf["fa_edges"])))
    intervals = pd.concat(frames, ignore_index=True)
    bfs = intervals.tier == "TierBFS_Malik"      # ff_source is needed for the MOR subsets
    source = dp.load_tier_bfs().set_index("row_id")["ff_source"]
    intervals.loc[bfs, "ff_source"] = source.loc[intervals.loc[bfs, "row_id"]].to_numpy()
    return intervals, T.summarise(intervals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--part4", default=str(PART4_DIR))
    ap.add_argument("--r1-base", default="CatBoost", help="base model of the R1 path (protocol: CatBoost)")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    git = require_clean(args.allow_dirty)
    grids, grids_source = load_final_grids(args.part4)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    record_environment(out)
    started = time.time()

    summaries = []
    for base in TUNED_BASES:
        folder = out / base
        folder.mkdir()
        intervals, coverage, fits = conformal(base, {base: grids[base]})
        intervals.to_csv(folder / "predictions_intervals.csv", index=False)
        coverage.to_csv(folder / "coverage_summary.csv", index=False)
        fits.to_csv(folder / "conformal_fits.csv", index=False)
        summaries.append(coverage.assign(base=f"{base} (tuned, pooled)"))
        print(f"[5.2] {base} done")

    label = f"{args.r1_base}_R1default"
    folder = out / label
    folder.mkdir()
    intervals, coverage = r1_default(args.r1_base)
    intervals.to_csv(folder / "predictions_intervals.csv", index=False)
    coverage.to_csv(folder / "coverage_summary.csv", index=False)
    summaries.append(coverage.assign(base=f"{args.r1_base} (library defaults, R1 code, Mondrian)"))

    part4 = pd.read_csv(Path(args.part4) / "coverage_summary.csv").assign(base="CatBoost (tuned, pooled; Part 4)")
    comparison = pd.concat([part4, *summaries], ignore_index=True)
    comparison.to_csv(out / "coverage_comparison.csv", index=False)
    print(comparison[["base", "target", "tier", "subset", "n", "covered", "coverage", "mean_width", "R2"]]
          .round(3).to_string(index=False))

    c6_path = dp.DATA_DIR / dp.C6_FILE
    run_config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "purpose": "R2 Part 5.2: conformal with XGBoost / ExtraTrees base models, and the R1 default path on corrected data",
        "tuned_bases": list(TUNED_BASES),
        "grids": {b: {k: [list(x) if isinstance(x, tuple) else x for x in v] for k, v in grids[b].items()}
                  for b in TUNED_BASES},
        "grids_source": grids_source,
        "tuned_conformal": {"tuning": "inner GroupKFold(3) on the 75 % proper-training part only",
                            "mondrian": False, "alpha": CONFIG["conformal"]["alpha"]},
        "r1_path": {"base": args.r1_base, "hyperparameters": "library defaults (make_model_factory)",
                    "code": "scripts/predict_tiers.py, unchanged", "mondrian": True,
                    "fa_edges": CONFIG["conformal"]["fa_edges"], "calib_size": CONFIG["conformal"]["calib_size"]},
        "corrections": {"C0_C1_C4_C5": "load time (data_prep.R2_CORRECTIONS = %s)" % dp.R2_CORRECTIONS,
                        "C6": {"file": dp.C6_FILE, "sha256": hashlib.sha256(c6_path.read_bytes()).hexdigest()}},
        "seed": SEED, "cpu_threads": os.cpu_count(),
        "minutes_total": round((time.time() - started) / 60, 1),
        "git": git,
    }
    (out / "run_config.json").write_text(json.dumps(run_config, indent=2, default=str))
    print(f"\n[5.2] done in {run_config['minutes_total']} min -> {out}/")


if __name__ == "__main__":
    main()
