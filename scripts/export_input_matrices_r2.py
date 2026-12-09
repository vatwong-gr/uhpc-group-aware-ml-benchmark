"""Export the 15 input matrices of the revised runs for a cell-by-cell check.

No model is fitted. Each matrix is checked against a reference schema (not in this
repository: row count, column count, first row_id, unique row_ids) before anything is written.

    python -m scripts.export_input_matrices_r2 --out runs/r2_input_matrices
"""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

from scripts import data_prep as dp
from scripts.r2_inputs import model_inputs
from scripts.revision_provenance import record_environment, require_clean

PROTOCOL_SHA256 = "28a0c5e30a7556ef9df11a44c9a17a38262d9fabdcb4ea30760a4585014022df"
PATCH_SHA256 = "376d64f991aeb4681b964f5744ea6bddeb88deb076a55ec86550de2c8d335314"

# Column sets copied from the reference schema (kept separate from
# data_prep so the check does not compare the code with itself).
FULL = ["cement_kg_m3", "fly_ash_kg_m3", "slag_kg_m3", "silica_fume_kg_m3", "nano_silica_kg_m3",
        "limestone_kg_m3", "sand_kg_m3", "coarse_agg_kg_m3", "max_agg_size_mm", "quartz_powder_kg_m3",
        "water_kg_m3", "superplasticizer_kg_m3", "ps_fiber_pct", "ps_fiber_dia_um", "ps_fiber_len_mm",
        "steel_fiber_pct", "steel_fiber_dia_mm", "steel_fiber_len_mm", "curing_days", "spec_width_mm",
        "spec_length_mm", "cement_strength_mpa", "cement_type_code", "cement_class_code"]
COMMON12 = ["cement_kg_m3", "fly_ash_kg_m3", "slag_kg_m3", "silica_fume_kg_m3", "nano_silica_kg_m3",
            "limestone_kg_m3", "quartz_powder_kg_m3", "sand_merged_kg_m3", "water_kg_m3",
            "superplasticizer_kg_m3", "steel_fiber_pct", "curing_days"]

# file name -> (rows, columns, first row_id), from the reference schema
SCHEMA = {
    "V1_fc_FULL": (613, 26, "V1_CS_0001"),
    "V1_fc_COMMON12": (613, 14, "V1_CS_0001"),
    "V1_ff_FULL": (316, 26, "V1_FS_0001"),
    "V1_ff_COMMON12": (316, 14, "V1_FS_0001"),
    "TierB_Marani_fc_COMMON12": (651, 14, "M810_0015"),
    "TierBFS_Malik_ff_COMMON12_indomain": (224, 15, "S10-F10__0000"),
    "TierBFS_Malik_ff_COMMON12_OOD": (66, 15, "SFQ__0005"),
    **{f"TierC_MSU_{t}_grade{g}_{c}": (11, 26 if c == "FULL" else 14, "M001")
       for t in ("fc", "ff") for g in (42.5, 52.5) for c in ("FULL", "COMMON12")},
}


def check_against_schema(mats):
    assert set(mats) == set(SCHEMA), f"file set differs: {sorted(set(mats) ^ set(SCHEMA))}"
    for name, (rows, cols, first) in SCHEMA.items():
        m = mats[name]
        assert len(m) == rows, f"{name}: {len(m)} rows, schema says {rows}"
        assert m.shape[1] == cols, f"{name}: {m.shape[1]} columns, schema says {cols}"
        assert m["row_id"].iloc[0] == first, f"{name}: first row_id {m['row_id'].iloc[0]}, schema says {first}"
        assert m["row_id"].is_unique, f"{name}: row_id not unique"
        target = "fc_mpa" if "_fc_" in name else "flexural_strength_mpa"
        expected = (["row_id"] + (FULL if name.endswith("FULL") else COMMON12) + [target]
                    + (["final_role"] if "Malik" in name else []))
        assert list(m.columns) == expected, f"{name}: columns differ from the schema"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/r2_input_matrices")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    git = require_clean(args.allow_dirty)
    mats = model_inputs()
    check_against_schema(mats)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    record_environment(out)

    sums, nan_cells = [], {}
    for name, m in mats.items():
        path = out / f"{name}.csv"
        m.to_csv(path, index=False)
        sums.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}")
        nan_cells[name] = int(m.isna().sum().sum())
    (out / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")

    run_config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "purpose": "R2 protocol (f) step 1: the 15 input matrices, no model fitted",
        "protocol_sha256": PROTOCOL_SHA256,
        "patch_sha256": PATCH_SHA256,
        "corrections": "C0, C1, C4, C5 at load time (data_prep.R2_CORRECTIONS = %s)" % dp.R2_CORRECTIONS,
        "rows_removed": {k: list(v) for k, v in dp.R2_DROPPED.items()},
        "rows_per_file": {k: len(v) for k, v in mats.items()},
        "nan_cells_per_file": nan_cells,
        "git": git,
    }
    (out / "run_config.json").write_text(json.dumps(run_config, indent=2))

    print(f"\n{len(mats)} matrices match the schema; written to {out}/")
    for name, m in mats.items():
        print(f"  {name + '.csv':42s} {len(m):4d} rows  {m.shape[1]:2d} cols  NaN cells {nan_cells[name]}")


if __name__ == "__main__":
    main()
