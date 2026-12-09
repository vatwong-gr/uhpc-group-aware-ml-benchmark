# DATA_SOURCES.md — File integrity reference

Every raw data file must match its SHA-256 below before the pipeline will
load it (`scripts/verify_data.py` enforces this automatically at the start
of every run).

Rules:
- Raw files are **IMMUTABLE** — never edit, never re-save (an Excel re-save
  changes the bytes and the hash). Open read-only or work on copies.
- If a hash mismatch is reported: STOP. Do not train. Re-obtain the file
  or contact the corresponding author.
- Hashes of the MSU and Marani files were checked against independently
  recorded digest fragments (MSU `5be206a1…`, Marani `bb3b76f9…9768`). The V1
  hash is self-computed; its values are identical to the Mendeley release
  (Supplementary Material, Section S1).

## Files read by the pipeline

| File | SHA-256 | Status |
|---|---|---|
| Mahjoubi2021_V1_labeled.xlsx | ba4a649a76104cc9126f63e773e88e1561ffd820d894df74acab14926bd3d5d3 | self-computed; values identical to the Mendeley release (Supplementary S1) |
| MSU_RPC_2026_v1schema.xlsx | 5be206a1b7b929f620ccdf5d28b9f40bf33499f58a8ff85831fe81a66ca714cc | verified against the recorded digest fragment |
| Marani810_testready_v1schema.xlsx | bb3b76f96dfb18de0dbfbb05145e2d4a67586397d89230902bf6af9496739768 | verified against the recorded digest fragments (start and end) |
| TierBFS_external_test_cmd60.xlsx | e6d304e44aaca9478745ca3d76c79c36239729a1676016a52488c9272d03aed0 | Tier B-FS flexural external test set (301 rows, screened from the Malik compilation); self-computed |
| tierC_targets_C6.csv | ee09e7ef089b8c4790f6a3487ccaca7572c5382ead222b229a2624d1f1abc9a3 | Tier C targets: 28-day mean strengths of the eleven experimental mixtures; published form, kept in this repository (`data/raw/`) |

## Not read by the pipeline (listed for completeness)

| File | SHA-256 | Status |
|---|---|---|
| Mahjoubi2022_V3_labeled.xlsx | 61b7e4ec247ea0f307a1c30654875c331c8920727d4c5cfa8d4e648f9c1a10cc | not read by this pipeline |
