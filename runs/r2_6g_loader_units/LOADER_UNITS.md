# 6g: units and conversions in the four loaders

Code: `scripts/data_prep.py` at commit `f82ac8f` (branch `ml01-r2`); line numbers refer to that file.
Ranges after C0-C6: `common12_ranges.csv` in this folder (`scripts/r2_loader_ranges.py`).

## Units of the model inputs (V1 schema, taken from the column names)

| Input | Unit |
|---|---|
| cement, fly ash, slag, silica fume, nano-silica, limestone, sand, coarse aggregate, quartz powder, water, superplasticiser (`*_kg_m3`) | kg/m3 |
| `sand_merged_kg_m3` (COMMON12) | kg/m3; sand + coarse aggregate, built at line 132 |
| `steel_fiber_pct`, `ps_fiber_pct` | % by volume |
| `steel_fiber_dia_mm`, `steel_fiber_len_mm`, `ps_fiber_len_mm`, `max_agg_size_mm`, `spec_width_mm`, `spec_length_mm` | mm |
| `ps_fiber_dia_um` | µm |
| `curing_days` | days |
| `cement_strength_mpa` | MPa, used as a category |
| `cement_type_code`, `cement_class_code` | codes, used as categories |
| targets `fc_mpa`, `flexural_strength_mpa` | MPa |

## V1 training data: `load_training`, line 136

- The file is in the V1 schema; every input is read in the unit of its column name. **No unit conversion in code.**
- C1 (lines 162-164): `steel_fiber_pct` 8.0 (mass % of concrete) -> 2.461538 (% by volume); fc 41 rows, ff 29 rows.
- C5 (line 168): rows with mass without fibre > 3000 kg/m3 excluded (fc 5, ff 0).
- `sand_merged_kg_m3` added at line 172 (function at lines 129-132).

## Tier B, Marani: `load_marani`, line 243

- The file (`Marani810_testready_v1schema.xlsx`) was prepared in the V1 schema, with steel fibre already converted from kg/m3 (÷ 78.5) when the file was written. **No unit conversion in code.** The range of `steel_fiber_pct` (0-2.98) confirms % by volume.
- C5 (line 250): 0 rows excluded.
- `sand_merged_kg_m3` added at line 251.

## Tier B-FS, Malik: `load_tier_bfs`, line 293

- Column names are mapped to the V1 schema by `MALIK_TO_V1` (lines 80-85), applied at line 324. The ten mass inputs are kg/m3 in the source and map one to one.
- **`fiber_kg` (kg/m3) -> `steel_fiber_pct` (% by volume)**: `MALIK_TO_V1` renames it with no conversion (line 84 now; line 43 at the R1 commit 522c19c), which was the error behind C0. C0 now sets `steel_fiber_pct = fiber_kg / 78.5`, blank -> 0 (lines 326-330).
- `coarse_agg_kg_m3` set to 0 (line 331) and `sand_merged_kg_m3` = Malik `sand` (line 332), because Malik's sand is already the merged aggregate.
- `curing_days` = 28 by assumption (line 336); the Malik flexural block has no age column.
- Target: `ff_mpa` (MPa), exposed as `strength` (line 338).
- C4 (line 351): 8 Ref-98 rows excluded. C5 (line 358): 3 rows excluded.

## Tier C, MSU: `load_msu`, line 269

- The file (`MSU_RPC_2026_v1schema.xlsx`) is in the V1 schema. **No unit conversion in code.**
- C5 (line 285): 0 rows excluded. C6 (line 287): targets replaced by the 28-day specimen means; inputs unchanged.
- `sand_merged_kg_m3` added at line 288.
- `cement_strength_mpa` is 42.5 in the file (an assumed grade); the 52.5 arm relabels this column only (`scripts/r2_inputs.py`, `msu_at_grade`).

## Result of the check

- No other column is mapped without a unit conversion. After C0-C6 every COMMON12 input lies in a range consistent with its unit in all six sets (`common12_ranges.csv`).
- Tier B-FS lies outside the V1 flexural training range on nine of the twelve COMMON12 inputs
  (all except nano-silica, limestone and curing age; `common12_ranges.csv`). These are
  extrapolations, not unit errors. The largest excursions:
  - steel fibre up to 7.95 % by volume (V1 max 3.0 after C1);
  - superplasticiser up to 104.7 kg/m3 (V1 max 52), kept as in the file under C3;
  - merged aggregate down to 385 kg/m3 (V1 min 816).
