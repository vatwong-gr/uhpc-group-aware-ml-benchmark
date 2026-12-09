"""Model inputs for the runs of the revised article.

Built in one place so that the matrices exported for checking and the
matrices the revised runs fit on are the same objects. Tier handling follows
predict_tiers.py: COMMON12 for Tier B and B-FS, FULL for Tier C, and the
grade 52.5 arm of Tier C relabels cement_strength_mpa only.
"""

import pandas as pd

from scripts import data_prep as dp

GRADES = (42.5, 52.5)


def _matrix(row_id, X, y, target):
    """row_id + inputs + target, in the column order of the export schema."""
    out = X.reset_index(drop=True).copy()
    out.insert(0, "row_id", pd.Series(row_id).astype(str).to_numpy())
    out[dp.TARGETS[target]["target_col"]] = pd.Series(y).to_numpy()
    return out


def msu_at_grade(msu, grade):
    """Tier C at an assumed cement grade, as in predict_tiers.py."""
    out = msu.copy()
    out["cement_strength_mpa"] = out["cement_strength_mpa"].astype("category")
    if grade != 42.5:   # the file records 42.5; 52.5 is a relabel only
        out["cement_strength_mpa"] = grade
        out["cement_strength_mpa"] = out["cement_strength_mpa"].astype("category")
    return out


def model_inputs():
    """All 15 input matrices, keyed by their export file name (no .csv)."""
    mats = {}

    for target in ("fc", "ff"):
        df = dp.load_training(target)
        for config in ("FULL", "COMMON12"):
            X, y, _, _ = dp.build_X_y(df, target, config)
            mats[f"V1_{target}_{config}"] = _matrix(df["row_id"], X, y, target)

    common12 = dp.FEATURE_CONFIGS["COMMON12"]

    mar = dp.load_marani()
    mats["TierB_Marani_fc_COMMON12"] = _matrix(mar["row_id"], mar[common12], mar["fc_mpa"], "fc")

    malik = dp.load_tier_bfs()   # flexural target is exposed as 'strength'
    for role, suffix in (("in_domain_headline", "indomain"), ("OOD_diagnostic", "OOD")):
        part = malik[malik["final_role"] == role]
        m = _matrix(part["row_id"], part[common12], part["strength"], "ff")
        m["final_role"] = role
        mats[f"TierBFS_Malik_ff_COMMON12_{suffix}"] = m

    for target in ("fc", "ff"):
        msu = dp.load_msu(target)
        y = msu[dp.TARGETS[target]["target_col"]]
        for grade in GRADES:
            msu_g = msu_at_grade(msu, grade)
            for config in ("FULL", "COMMON12"):
                X = msu_g[dp.FEATURE_CONFIGS[config]]
                mats[f"TierC_MSU_{target}_grade{grade}_{config}"] = _matrix(msu["mix_id"], X, y, target)

    return mats
