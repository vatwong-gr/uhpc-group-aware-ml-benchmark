"""Range of every COMMON12 input in each loader, after the load-time corrections.

A unit error shows up as one dataset sitting far outside the others (the Malik
fibre error looked like 36-624 against 0-8), so this table supports the
loader-units note written alongside it.

    python -m scripts.r2_loader_ranges --out runs/r2_6g_loader_units
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from scripts import data_prep as dp
from scripts.revision_provenance import record_environment, require_clean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/r2_6g_loader_units")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    git = require_clean(args.allow_dirty)
    sets = {"V1_fc": dp.load_training("fc"), "V1_ff": dp.load_training("ff"),
            "TierB_Marani": dp.load_marani(), "TierBFS_Malik": dp.load_tier_bfs(),
            "TierC_MSU_fc": dp.load_msu("fc"), "TierC_MSU_ff": dp.load_msu("ff")}

    rows = []
    for col in dp.FEATURE_CONFIGS["COMMON12"]:
        for name, df in sets.items():
            x = pd.to_numeric(df[col], errors="coerce")
            rows.append({"input": col, "dataset": name, "n": int(x.notna().sum()),
                         "min": x.min(), "median": x.median(), "max": x.max()})
    ranges = pd.DataFrame(rows)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    record_environment(out)
    ranges.to_csv(out / "common12_ranges.csv", index=False)
    (out / "run_config.json").write_text(json.dumps({
        "created": datetime.now().isoformat(timespec="seconds"),
        "purpose": "R2 6g: COMMON12 input ranges per loader, after C0-C6",
        "git": git,
    }, indent=2))

    wide = ranges.assign(range=ranges["min"].map("{:g}".format) + " - " + ranges["max"].map("{:g}".format))
    print(wide.pivot(index="input", columns="dataset", values="range")
              .reindex(dp.FEATURE_CONFIGS["COMMON12"]).to_string())
    print(f"\nWritten to {out}/")


if __name__ == "__main__":
    main()
