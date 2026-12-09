"""
predict_tiers.py  (external-tier predictions + intervals)
------------------------------------------------------------------
In the archived run.py runs the model is CatBoost with library defaults (500 iterations), selected
as the single algorithm with the lowest group-wise CV RMSE, excluding Stack.
For a target, this:
  1. fits it on the 75% proper-training groups and calibrates the intervals
     on the held-out 25% (split group-wise; see conformal.py),
  2. produces point predictions + split-conformal intervals for each
     external tier, and
  3. returns tidy rows for the predictions_intervals.csv layout:
     target, tier, row_id, y_true, y_pred, lo, hi, method, alpha (+ fa_band,
     final_role where relevant).

TIERS
  fc:
    - Tier B  (Marani-651): COMMON12 features, sand+coarse merged at runtime
    - Tier C  (MSU 11):     FULL features, run TWICE (cement grade 42.5/52.5)
  ff:
    - Tier B-FS (Malik, 290 after C4/C5): COMMON12 features; report ONLY the 224
      in_domain_headline rows for coverage; the 66 OOD_diagnostic rows are
      predicted but flagged final_role=OOD_diagnostic, NEVER pooled into
      headline coverage.
    - Tier C  (MSU 11):     FULL features, dual cement grade

Every interval is SPLIT conformal (conformal.py) -> the 1-alpha
guarantee. Conformal calibration uses the training data, group-safe.
"""

import numpy as np
import pandas as pd

from scripts.conformal import conformal_plain, conformal_mondrian
from scripts.data_prep import (build_X_y, get_groups, load_marani, load_msu,
                               load_tier_bfs, TARGETS)


def _predict_tier(estimator, X_train, y_train, groups_train, fa_train,
                  X_eval, y_eval, row_ids, fa_eval, *, target, tier,
                  alpha, calib_size, seed, mondrian, fa_edges):
    """One tier -> ConformalResult (plain or Mondrian)."""
    if mondrian:
        return conformal_mondrian(
            estimator, X_train, y_train, groups_train, fa_train,
            X_eval, y_eval, row_ids, fa_eval,
            target=target, tier=tier, alpha=alpha,
            calib_size=calib_size, seed=seed, fa_edges=fa_edges)
    return conformal_plain(
        estimator, X_train, y_train, groups_train,
        X_eval, y_eval, row_ids,
        target=target, tier=tier, alpha=alpha,
        calib_size=calib_size, seed=seed)


def predict_all_tiers(model_factory, df_train, target, *, alpha=0.10,
                      calib_size=0.25, seed=42, mondrian=True,
                      fa_edges=(15.0, 30.0), cement_grades=(42.5, 52.5)):
    """
    Produce interval predictions for every external tier of one target.

    model_factory(numeric_cols, categorical_cols) -> an UNFITTED sklearn
    pipeline (preprocessing + estimator). A factory is required, not a
    single model, because different tiers use different feature
    configurations: fc's Tier B uses COMMON12 (12 numeric, 0 categorical)
    while Tier C uses FULL (21 numeric + 3 categorical). Each tier gets a
    pipeline whose preprocessing matches the columns it will actually see.
    conformal.py then clones + fits that pipeline inside the group-safe
    split. df_train is the flag-cleaned V1 training frame (row_id column).
    """
    groups_train = get_groups(df_train, target).to_numpy()
    fa_col = "fly_ash_kg_m3"
    fa_train = df_train[fa_col].to_numpy()

    Xtr12, ytr, nums12, cats12 = build_X_y(df_train, target, "COMMON12")
    XtrFULL, _, numsF, catsF = build_X_y(df_train, target, "FULL")
    model12 = model_factory(nums12, cats12)     # for COMMON12 tiers
    modelFULL = model_factory(numsF, catsF)     # for FULL tiers

    frames = []

    # ---- CV tier (in-domain baseline, FULL features) ----------------------
    from scripts.conformal import conformal_cv_tier
    row_ids_train = (df_train["row_id"].to_numpy() if "row_id" in df_train.columns
                     else np.arange(len(df_train)))
    cv_res = conformal_cv_tier(
        model_factory(numsF, catsF), XtrFULL, ytr, groups_train, fa_train,
        row_ids_train, target=target, n_splits=5, alpha=alpha, seed=seed,
        fa_edges=fa_edges)
    frames.append(cv_res)

    # ---- Tier B (fc only): Marani-651, COMMON12 ---------------------------
    if target == "fc":
        mar = load_marani(verify=False)
        Xb = mar[Xtr12.columns]
        yb = mar[TARGETS["fc"]["target_col"]] if TARGETS["fc"]["target_col"] in mar.columns else mar["fc_mpa"]
        fb = mar[fa_col] if fa_col in mar.columns else mar["fly_ash_kg_m3"]
        res = _predict_tier(model12, Xtr12, ytr, groups_train, fa_train,
                            Xb, yb.to_numpy(), mar["row_id"] if "row_id" in mar.columns else np.arange(len(mar)),
                            fb.to_numpy(), target=target, tier="TierB_Marani",
                            alpha=alpha, calib_size=calib_size, seed=seed,
                            mondrian=mondrian, fa_edges=fa_edges)
        frames.append(res.predictions)

    # ---- Tier B-FS (ff only): Malik-290 after C4/C5, COMMON12, OOD kept separate ------
    if target == "ff":
        malik = load_tier_bfs(verify=False)
        Xbfs = malik[Xtr12.columns]
        res = _predict_tier(model12, Xtr12, ytr, groups_train, fa_train,
                            Xbfs, malik["strength"].to_numpy(), malik["row_id"],
                            malik["fa_mass"].to_numpy(), target=target,
                            tier="TierBFS_Malik", alpha=alpha,
                            calib_size=calib_size, seed=seed,
                            mondrian=mondrian, fa_edges=fa_edges)
        # attach the governance role so coverage code can exclude OOD from headline
        preds = res.predictions.reset_index(drop=True)
        preds["final_role"] = malik["final_role"].to_numpy()
        frames.append(preds)

    # ---- Tier C (both targets): MSU 11, FULL, dual cement grade -----------
    msu = load_msu(target, verify=False)
    ycol = TARGETS[target]["target_col"]
    msu_y = msu[ycol].to_numpy() if ycol in msu.columns else msu["strength"].to_numpy()
    for grade in cement_grades:
        msu_g = msu.copy()
        msu_g["cement_strength_mpa"] = msu_g["cement_strength_mpa"].astype("category")
        # (grade sensitivity: the file's assumed grade is 42.5; for the 52.5
        #  arm we relabel the categorical so the model sees the alternative.)
        if grade != 42.5:
            msu_g["cement_strength_mpa"] = grade
            msu_g["cement_strength_mpa"] = msu_g["cement_strength_mpa"].astype("category")
        Xc = msu_g[XtrFULL.columns]
        fc_fa = msu_g[fa_col].to_numpy() if fa_col in msu_g.columns else np.zeros(len(msu_g))
        res = _predict_tier(modelFULL, XtrFULL, ytr, groups_train, fa_train,
                            Xc, msu_y, msu["mix_id"] if "mix_id" in msu.columns else np.arange(len(msu)),
                            fc_fa, target=target, tier=f"TierC_MSU_grade{grade}",
                            alpha=alpha, calib_size=calib_size, seed=seed,
                            mondrian=mondrian, fa_edges=fa_edges)
        preds = res.predictions.reset_index(drop=True)
        # MSU subset tag (in_domain vs ood_ca) always reported separately
        if "subset_tag" in msu.columns:
            preds["subset_tag"] = msu["subset_tag"].to_numpy()
        preds["cement_grade_assumed"] = grade
        frames.append(preds)

    return pd.concat(frames, ignore_index=True)


def headline_coverage(pred_df: pd.DataFrame) -> pd.DataFrame:
    """
    Coverage per (target, tier), EXCLUDING OOD_diagnostic rows from any
    headline number (they are diagnostic only). Rows without y_true are
    skipped. Returns a small summary frame for report.json / the checklist.
    """
    df = pred_df.copy()
    if "final_role" in df.columns:
        df = df[df["final_role"].fillna("in_domain_headline") != "OOD_diagnostic"]
    df = df.dropna(subset=["y_true"])
    rows = []
    for (t, tier), g in df.groupby(["target", "tier"]):
        covered = ((g.y_true >= g.lo) & (g.y_true <= g.hi)).mean()
        rows.append({"target": t, "tier": tier, "n": len(g),
                     "coverage": round(float(covered), 4),
                     "mean_width": round(float((g.hi - g.lo).mean()), 3)})
    return pd.DataFrame(rows)
