"""
sanity_checks.py - standalone leakage & integrity checks for the P_ML01 pipeline.

Run this yourself BEFORE every push. Every check prints [PASS]/[FAIL]/[SKIP];
exit code is 1 if anything FAILs.

Usage:
    python sanity_checks.py --data <Mahjoubi2021_V1_labeled.xlsx> \
        [--folds results/fold_assignments.csv] \
        [--intervals results/predictions_intervals.csv] \
        [--metrics results/cv_metrics.csv]

File formats expected = the M4 output contract in IMPLEMENTATION_BRIEF_FOR_DHRUV.md.
The dataset file is opened READ-ONLY and never modified.

Two layers (R2): the raw-file check confirms the Excel file is untouched;
the corrected-data check runs the pipeline's own loaders (data_prep), so the
row and group counts include the load-time corrections C0, C1, C4 and C5.
"""

import argparse
import sys

import pandas as pd

from scripts import data_prep as dp

# The 21 composition columns that define mixture identity (GROUPING_SPEC).
COMP_COLS = [
    "cement_kg_m3", "cement_strength_mpa", "cement_type_code", "cement_class_code",
    "fly_ash_kg_m3", "slag_kg_m3", "silica_fume_kg_m3", "nano_silica_kg_m3",
    "limestone_kg_m3", "sand_kg_m3", "coarse_agg_kg_m3", "max_agg_size_mm",
    "quartz_powder_kg_m3", "water_kg_m3", "superplasticizer_kg_m3",
    "ps_fiber_pct", "ps_fiber_dia_um", "ps_fiber_len_mm",
    "steel_fiber_pct", "steel_fiber_dia_mm", "steel_fiber_len_mm",
]
SHEETS = {"fc": "Compressive strength", "ff": "Flexural strength"}
EXPECTED_OK = {"fc": 618, "ff": 316}   # raw file, data_flag == ok

# Corrected data as returned by data_prep (R2 load-time corrections).
EXPECTED_CORRECTED = {
    "V1 fc rows": 613,                # 618 - 5 removed by C5 (V1_CS_0173..0177)
    "V1 ff rows": 316,                # C1 changes 29 values, removes no rows
    "V1 fc groups": 198,              # 199 - 1 mixture removed by C5
    "V1 ff groups": 137,              # unchanged
    "Tier B Marani rows": 651,        # C5 removes no rows
    "Tier B-FS in-domain rows": 224,  # 235 - 8 (C4, Ref-98) - 3 (C5)
    "Tier B-FS OOD rows": 66,         # unchanged
    "Tier C MSU fc rows": 11,         # unchanged
    "Tier C MSU ff rows": 11,         # unchanged
}
# 5.5 (--as-published): V1 without C1 and C5; the other sets keep their corrections
EXPECTED_AS_PUBLISHED = {**EXPECTED_CORRECTED, "V1 fc rows": 618, "V1 fc groups": 199}
VALID_TARGETS = set(SHEETS)
COVERAGE_LO, COVERAGE_HI = 0.85, 0.95

_failures = []


def report(name: str, ok: bool | None, detail: str = "") -> None:
    if ok is None:
        print(f"[SKIP] {name}" + (f" - {detail}" if detail else ""))
    elif ok:
        print(f"[PASS] {name}" + (f" - {detail}" if detail else ""))
    else:
        print(f"[FAIL] {name}" + (f" - {detail}" if detail else ""))
        _failures.append(name)


def load_sheets(data_path: str) -> dict:
    out = {}
    for tgt, sheet in SHEETS.items():
        df = pd.read_excel(data_path, sheet_name=sheet)
        ok = df[df["data_flag"] == "ok"].copy()
        ok["_comp_key"] = list(map(tuple, ok[COMP_COLS].round(6).to_numpy()))
        out[tgt] = ok
    return out


def check_row_counts(sheets: dict) -> None:
    for tgt, df in sheets.items():
        n = len(df)
        report(f"raw row count ({tgt})", n == EXPECTED_OK[tgt],
               f'ok rows = {n}, expected {EXPECTED_OK[tgt]}')


def comp_key(df: pd.DataFrame) -> list:
    return list(map(tuple, df[COMP_COLS].round(6).to_numpy()))


def load_corrected() -> dict:
    """V1 training sets and tiers through data_prep, as the pipeline loads them."""
    v1 = {}
    for tgt in SHEETS:
        df = dp.load_training(tgt)
        df["_comp_key"] = comp_key(df)   # built from corrected values (C1)
        v1[tgt] = df
    malik = dp.load_tier_bfs()
    return {"v1": v1, "marani": dp.load_marani(), "malik": malik,
            "msu_fc": dp.load_msu("fc"), "msu_ff": dp.load_msu("ff")}


def check_corrected_counts(data: dict, expected_counts: dict, label: str) -> None:
    v1, malik = data["v1"], data["malik"]
    got = {
        "V1 fc rows": len(v1["fc"]),
        "V1 ff rows": len(v1["ff"]),
        # counted from the composition key, independently of data_prep.get_groups
        "V1 fc groups": pd.Series(v1["fc"]["_comp_key"]).nunique(),
        "V1 ff groups": pd.Series(v1["ff"]["_comp_key"]).nunique(),
        "Tier B Marani rows": len(data["marani"]),
        "Tier B-FS in-domain rows": int((malik["final_role"] == "in_domain_headline").sum()),
        "Tier B-FS OOD rows": int((malik["final_role"] == "OOD_diagnostic").sum()),
        "Tier C MSU fc rows": len(data["msu_fc"]),
        "Tier C MSU ff rows": len(data["msu_ff"]),
    }
    for name, expected in expected_counts.items():
        report(f"{label} {name}", got[name] == expected, f"{got[name]}, expected {expected}")


def check_folds(sheets: dict, folds_path: str | None) -> None:
    if not folds_path:
        report("group integrity (folds)", None, "no --folds file given")
        return
    folds = pd.read_csv(folds_path)
    need = {"target", "row_id", "group_id", "outer_fold"}
    if not need.issubset(folds.columns):
        report("group integrity (folds)", False,
               f"fold_assignments.csv missing columns: {sorted(need - set(folds.columns))}")
        return
    bad_targets = set(folds["target"]) - VALID_TARGETS
    report("targets are fc/ff only (folds)", not bad_targets,
           f"unexpected targets: {sorted(bad_targets)}" if bad_targets else "fc, ff")
    for tgt in sorted(set(folds["target"]) & VALID_TARGETS):
        sub = folds[folds["target"] == tgt]
        df = sheets[tgt]
        merged = sub.merge(df[["row_id", "_comp_key"]], on="row_id", how="left")
        missing = merged["_comp_key"].isna().sum()
        report(f"fold rows exist in data ({tgt})", missing == 0,
               f"{missing} row_ids not found in corrected data" if missing else f"{len(sub)} rows matched")
        # 1) a declared group must sit in exactly one fold (=> never train AND val)
        g2f = merged.groupby("group_id")["outer_fold"].nunique()
        split_groups = g2f[g2f > 1]
        report(f"no group in both train and val ({tgt})", len(split_groups) == 0,
               f"{len(split_groups)} group_ids span multiple folds: "
               f"{list(split_groups.index[:5])}" if len(split_groups) else
               f"{g2f.size} groups, each in exactly one fold")
        # 2) identical composition (recomputed key) must never straddle folds,
        #    even if the declared group_id says otherwise (catches similarity ids)
        k2f = merged.dropna(subset=["_comp_key"]).groupby("_comp_key")["outer_fold"].nunique()
        straddle = k2f[k2f > 1]
        report(f"no train-test overlap on composition key ({tgt})", len(straddle) == 0,
               f"{len(straddle)} identical mixtures appear in more than one fold"
               if len(straddle) else f"{k2f.size} unique mixtures, all fold-consistent")


def check_intervals(intervals_path: str | None) -> None:
    if not intervals_path:
        report("coverage check (intervals)", None, "no --intervals file given")
        return
    iv = pd.read_csv(intervals_path)
    need = {"target", "tier", "row_id", "y_true", "y_pred", "lo", "hi", "method", "alpha"}
    if not need.issubset(iv.columns):
        report("coverage check (intervals)", False,
               f"predictions_intervals.csv missing columns: {sorted(need - set(iv.columns))}")
        return
    bad_targets = set(iv["target"]) - VALID_TARGETS
    report("targets are fc/ff only (intervals)", not bad_targets,
           f"unexpected targets: {sorted(bad_targets)}" if bad_targets else "fc, ff")
    # OOD rows must not be pooled into headline coverage
    if "final_role" in iv.columns:
        pooled = iv[(iv.get("final_role") == "OOD_diagnostic")]
        headline = iv[~(iv.get("final_role") == "OOD_diagnostic")]
        if len(pooled):
            cov_ood = ((pooled.y_true >= pooled.lo) & (pooled.y_true <= pooled.hi)).mean()
            print(f"[INFO] OOD_diagnostic rows: {len(pooled)} "
                  f"(coverage {cov_ood:.1%} - diagnostic only, no pass/fail, never pooled)")
    else:
        headline = iv
    # The [0.85, 0.95] gate applies ONLY to in-domain tiers where split
    # conformal's guarantee is expected to hold: the CV tier and Tier C
    # (MSU experimental). External-transfer tiers (Tier B Marani, Tier B-FS
    # Malik) are EXPECTED to fall outside the window under distribution
    # shift -- that under-coverage is a reported finding, not a failure
    # (ratified 2026-07-29). They are reported as INFO, no pass/fail.
    def _is_gated(tier_name: str) -> bool:
        return tier_name.startswith("TierC") or tier_name.startswith("CV")

    for (tgt, tier), grp in headline.groupby(["target", "tier"]):
        cov = ((grp.y_true >= grp.lo) & (grp.y_true <= grp.hi)).mean()
        if _is_gated(tier):
            # One-sided gate (professor 2026-07-31, Q1): require coverage
            # >= COVERAGE_LO only. Over-coverage is the SAFE direction, and
            # for small-n tiers (e.g. Tier C, n=11) the only reachable values
            # near target are 90.9% or 100% -- a two-sided upper bound would
            # wrongly fail a perfectly-safe 100%. In-domain under-coverage is
            # still caught by the lower bound.
            ok = cov >= COVERAGE_LO
            report(f"coverage >= {COVERAGE_LO} ({tgt}/{tier})", ok,
                   f"empirical {cov:.1%} on n={len(grp)}")
        else:
            print(f"[INFO] external tier {tgt}/{tier}: coverage {cov:.1%} on "
                  f"n={len(grp)} - expected outside window (distribution shift), "
                  f"no pass/fail")
    sane = (iv.lo <= iv.hi).all()
    report("intervals well-formed (lo <= hi)", bool(sane))


def check_metrics(metrics_path: str | None) -> None:
    if not metrics_path:
        report("targets are fc/ff only (metrics)", None, "no --metrics file given")
        return
    m = pd.read_csv(metrics_path)
    if "target" not in m.columns:
        report("targets are fc/ff only (metrics)", False, "cv_metrics.csv has no 'target' column")
        return
    bad = set(m["target"]) - VALID_TARGETS
    report("targets are fc/ff only (metrics)", not bad,
           f"unexpected targets: {sorted(bad)}" if bad else "fc, ff")


def main() -> int:
    ap = argparse.ArgumentParser(description="P_ML01 sanity checks (run before every push)")
    ap.add_argument("--data", required=True, help="path to Mahjoubi2021_V1_labeled.xlsx")
    ap.add_argument("--folds", default=None, help="results/fold_assignments.csv")
    ap.add_argument("--intervals", default=None, help="results/predictions_intervals.csv")
    ap.add_argument("--metrics", default=None, help="results/cv_metrics.csv")
    ap.add_argument("--as-published", action="store_true",
                    help="5.5: V1 as published (C1 and C5 off), e.g. to check 5.5's fold file")
    args = ap.parse_args()

    sheets = load_sheets(args.data)          # raw file, read-only
    check_row_counts(sheets)
    dp.V1_AS_PUBLISHED = args.as_published
    corrected = load_corrected()             # as the pipeline sees it
    if args.as_published:
        check_corrected_counts(corrected, EXPECTED_AS_PUBLISHED, "as-published")
    else:
        check_corrected_counts(corrected, EXPECTED_CORRECTED, "corrected")
    check_folds(corrected["v1"], args.folds)
    check_intervals(args.intervals)
    check_metrics(args.metrics)

    print("-" * 60)
    if _failures:
        print(f"RESULT: FAIL ({len(_failures)} check(s) failed: {_failures})")
        return 1
    print(f"RESULT: ALL GREEN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
