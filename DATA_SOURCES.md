# DATA_SOURCES.md — File integrity reference

Every raw data file must match its SHA-256 below before the pipeline will
load it (`scripts/verify_data.py` enforces this automatically at the start
of every run).

Rules:
- Raw files are **IMMUTABLE** — never edit, never re-save (an Excel re-save
  changes the bytes and the hash). Open read-only or work on copies.
- If a hash mismatch is reported: STOP. Do not train. Re-download the file
  or escalate.
- Hashes verified against the fragments circulated by e-mail
  (MSU `5be206a1…`, Marani `bb3b76f9…9768`) and the P2 outline (V3
  `61b7e4ec…`). V1's full hash was never circulated; the value below is
  self-computed and awaits official confirmation.

## Paper 1 

| File | SHA-256 | Status |
|---|---|---|
| Mahjoubi2021_V1_labeled.xlsx | ba4a649a76104cc9126f63e773e88e1561ffd820d894df74acab14926bd3d5d3 | self-computed — PENDING official confirmation |
| MSU_RPC_2026_v1schema.xlsx | 5be206a1b7b929f620ccdf5d28b9f40bf33499f58a8ff85831fe81a66ca714cc | verified vs e-mail fragment |
| Marani810_testready_v1schema.xlsx | bb3b76f96dfb18de0dbfbb05145e2d4a67586397d89230902bf6af9496739768 | verified vs e-mail fragment (start + end) |


