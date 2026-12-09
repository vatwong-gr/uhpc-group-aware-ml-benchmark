"""Tiers for the main run of the revised article (runs/r2_part4).

Per target: the in-domain CV tier, one tuned COMMON12 model (Tier B Marani for
fc, Tier B-FS Malik for ff) and one tuned FULL model (Tier C MSU at both cement
grades). Inputs are the matrices from r2_inputs.model_inputs(), the ones exported
for checking. Output rows keep the columns and tier names of the first version, so visualize.py reads
them unchanged.
"""

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from scripts import data_prep as dp
from scripts import r2_conformal as RC
from scripts.r2_inputs import GRADES


def split_xy(matrix, target):
    """Inputs, target and row_ids of one input matrix."""
    tcol = dp.TARGETS[target]["target_col"]
    X = matrix.drop(columns=[c for c in ("row_id", tcol, "final_role") if c in matrix.columns])
    return X, matrix[tcol], matrix["row_id"].to_numpy()


def base_for(base, X):
    """(pipeline, search space) of the base model, matched to X's columns."""
    cats = [c for c in X.columns if c in dp.CATEGORICAL_FEATURES]
    return base([c for c in X.columns if c not in cats], cats)


def training(mats, target, config):
    """V1 training inputs for one feature set, with the mixture group of each row."""
    X, y, ids = split_xy(mats[f"V1_{target}_{config}"], target)
    df = dp.load_training(target)
    groups = dp.get_groups(df, target).set_axis(df["row_id"].to_numpy()).loc[ids].to_numpy()
    return X, y, groups, ids


def cv_tier(mats, target, base, seed=RC.SEED):
    X, y, groups, ids = training(mats, target, "FULL")
    pipe, space = base_for(base, X)
    rows, fits = RC.cv_tier(pipe, space, X, y, groups, ids, target=target, seed=seed)
    return rows, [{"target": target, "model": "CV_FULL", **f} for f in fits]


def external_tiers(mats, target, base, seed=RC.SEED):
    """Tier B / B-FS from the COMMON12 model and Tier C from the FULL model.
    seed sets the 75/25 calibration split of both models (default 42, as in runs/r2_part4)."""
    rows, fits = [], []

    X, y, groups, _ = training(mats, target, "COMMON12")
    model, q, info = RC.calibrated_model(*base_for(base, X), X, y, groups, seed=seed)
    fits.append({"target": target, "model": "external_COMMON12", **info})
    if target == "fc":
        Xe, ye, ids = split_xy(mats["TierB_Marani_fc_COMMON12"], "fc")
        rows.append(RC.intervals(model, q, Xe, ye, ids, target="fc", tier="TierB_Marani"))
    else:
        source = dp.load_tier_bfs().set_index("row_id")["ff_source"]
        for part in ("indomain", "OOD"):
            m = mats[f"TierBFS_Malik_ff_COMMON12_{part}"]
            Xe, ye, ids = split_xy(m, "ff")
            r = RC.intervals(model, q, Xe, ye, ids, target="ff", tier="TierBFS_Malik")
            r["final_role"] = m["final_role"].to_numpy()
            r["ff_source"] = source.loc[ids].to_numpy()
            rows.append(r)

    X, y, groups, _ = training(mats, target, "FULL")
    model, q, info = RC.calibrated_model(*base_for(base, X), X, y, groups, seed=seed)
    fits.append({"target": target, "model": "external_FULL", **info})
    subset = dp.load_msu(target).set_index("mix_id")["subset_tag"]
    for grade in GRADES:
        Xe, ye, ids = split_xy(mats[f"TierC_MSU_{target}_grade{grade}_FULL"], target)
        r = RC.intervals(model, q, Xe, ye, ids, target=target, tier=f"TierC_MSU_grade{grade}")
        r["subset_tag"] = subset.loc[ids].to_numpy()
        r["cement_grade_assumed"] = grade
        rows.append(r)

    return pd.concat(rows, ignore_index=True), fits


def clopper_pearson(k, n, level=0.95):
    """Exact two-sided binomial interval for a coverage of k out of n."""
    a = 1 - level
    low = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    high = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return float(low), float(high)


def _reported_sets(rows):
    """The sets reported in the article, per target and tier."""
    for (target, tier), g in rows.groupby(["target", "tier"], sort=False):
        if tier == "TierBFS_Malik":
            yield target, tier, "in_domain_headline", g[g.final_role == "in_domain_headline"]
            yield target, tier, "OOD_diagnostic", g[g.final_role == "OOD_diagnostic"]
            yield target, tier, "MOR_all", g[g.ff_source == "MOR"]
            yield target, tier, "MOR_in_domain_headline", g[(g.ff_source == "MOR") & (g.final_role == "in_domain_headline")]
        elif tier.startswith("TierC"):
            yield target, tier, "all", g
            for tag in ("in_domain", "ood_ca"):
                yield target, tier, tag, g[g.subset_tag == tag]
        else:
            yield target, tier, "all", g


def summarise(rows):
    """Coverage, mean width, R2, RMSE and MAE per reported set; Tier C adds k of n
    and the Clopper-Pearson bounds of the coverage."""
    out = []
    for target, tier, subset, g in _reported_sets(rows):
        covered = int(((g.y_true >= g.lo) & (g.y_true <= g.hi)).sum())
        line = {"target": target, "tier": tier, "subset": subset, "n": len(g),
                "covered": covered, "coverage": covered / len(g),
                "mean_width": float((g.hi - g.lo).mean()),
                "R2": r2_score(g.y_true, g.y_pred), "RMSE": float(np.sqrt(mean_squared_error(g.y_true, g.y_pred))),
                "MAE": mean_absolute_error(g.y_true, g.y_pred)}
        if tier.startswith("TierC"):
            line["cp_low"], line["cp_high"] = clopper_pearson(covered, len(g))
        out.append(line)
    return pd.DataFrame(out)
