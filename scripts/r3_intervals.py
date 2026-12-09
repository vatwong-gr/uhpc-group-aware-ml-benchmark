"""Fits of runs/r2_part5_2b rebuilt for the new interval methods.

Every fit of runs/r2_part5_2b is rebuilt from its saved tuned settings (no grid
search) on the same group-wise calibration split, and the refitted predictions
are checked against that run's predictions before a new interval is made.
A fit is one of: CV_FULL in each outer fold, external_COMMON12 (Tier B / B-FS)
and external_FULL (Tier C, both cement grades), per target, base and seed.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

from scripts import data_prep as dp
from scripts import models as M
from scripts import r2_tiers as T
from scripts.conformal import _conformal_quantile, group_safe_calibration_split
from scripts.r2_conformal import ALPHA, CALIB_SIZE
from scripts.r2_inputs import GRADES, model_inputs
from scripts.run_r2_part4 import SEED

R2_RUN = Path("runs/r2_part5_2b")
BASES = ("CatBoost", "XGBoost", "ExtraTrees")
REFIT_TOL = 1e-9
# Settings fixed for the runs, recorded in each run_config.json
CLARIFICATIONS = {
    "1": "B2 limitation rule counted per arm; met if either arm meets it",
    "2": "B5 crossed quantiles sorted on calibration and evaluation records, counted separately",
    "3": "B10 reading 5 (out-of-fold base models) applies to B3 only",
    "4": "B5 quantile models random_state 42",
    "5": "fly-ash subgroup width = median over runs of the within-run mean width; reported over the 30 "
         "runs (3 bases x 10 seeds) and per base over its 10 runs",
    "6": "B3: n_jobs = 1 for every ExtraTrees estimator (base regressor and sigma), so that sigma is "
         "repeatable; supersedes B10 reading 4 for B3",
}


class Fit:
    """One fit of runs/r2_part5_2b: its training rows, evaluation sets and tuned settings."""

    def __init__(self, target, model, outer_fold, X, y, groups, evals):
        self.target, self.model, self.outer_fold = target, model, outer_fold
        self.X, self.y, self.groups, self.evals = X, y, np.asarray(groups), evals

    def key(self):
        return self.target, self.model, self.outer_fold


def _eval_set(X, y, ids, tier, **extra):
    return {"X": X, "y": y, "ids": ids, "tier": tier, "extra": extra}


def r2_fits(mats, target):
    """The fits of runs/r2_part5_2b for one target, in the order of r2_tiers."""
    fits = []
    X, y, groups, ids = T.training(mats, target, "FULL")
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, groups)):
        held = _eval_set(X.iloc[te], y.iloc[te], ids[te], "CV_indomain", outer_fold=fold)
        fits.append(Fit(target, "CV_FULL", fold, X.iloc[tr], y.iloc[tr], groups[tr], [held]))

    X, y, groups, _ = T.training(mats, target, "COMMON12")
    if target == "fc":
        evals = [_eval_set(*T.split_xy(mats["TierB_Marani_fc_COMMON12"], "fc"), "TierB_Marani")]
    else:
        source = dp.load_tier_bfs().set_index("row_id")["ff_source"]
        evals = []
        for part in ("indomain", "OOD"):
            m = mats[f"TierBFS_Malik_ff_COMMON12_{part}"]
            Xe, ye, ie = T.split_xy(m, "ff")
            evals.append(_eval_set(Xe, ye, ie, "TierBFS_Malik", final_role=m["final_role"].to_numpy(),
                                   ff_source=source.loc[ie].to_numpy()))
    fits.append(Fit(target, "external_COMMON12", None, X, y, groups, evals))

    X, y, groups, _ = T.training(mats, target, "FULL")
    subset = dp.load_msu(target).set_index("mix_id")["subset_tag"]
    evals = []
    for grade in GRADES:
        Xe, ye, ie = T.split_xy(mats[f"TierC_MSU_{target}_grade{grade}_FULL"], target)
        evals.append(_eval_set(Xe, ye, ie, f"TierC_MSU_grade{grade}",
                               subset_tag=subset.loc[ie].to_numpy(), cement_grade_assumed=grade))
    fits.append(Fit(target, "external_FULL", None, X, y, groups, evals))
    return fits


def tuned_settings(run=R2_RUN):
    """{(base, seed, target, model, outer_fold): params} from conformal_fits.csv."""
    f = pd.read_csv(Path(run) / "conformal_fits.csv")
    out = {}
    for r in f.itertuples():
        fold = None if pd.isna(r.outer_fold) else int(r.outer_fold)
        out[(r.base, int(r.seed), r.target, r.model, fold)] = ast.literal_eval(r.best_params)
    return out


def tuned_pipeline(base, X, params):
    cats = [c for c in X.columns if c in dp.CATEGORICAL_FEATURES]
    pipe, _ = M.get_algorithms([c for c in X.columns if c not in cats], cats, random_state=SEED)[base]
    return clone(pipe).set_params(**params)


def split(fit, seed):
    return group_safe_calibration_split(fit.X, fit.y, fit.groups, CALIB_SIZE, seed)


def r2_predictions(run=R2_RUN):
    p = pd.read_csv(Path(run) / "predictions_intervals.csv")
    return p.set_index(["base", "seed", "target", "tier", "row_id"]).y_pred


def check_refit(model, fit, base, seed, reference):
    """Largest |refitted y_pred - stored y_pred| over the fit's evaluation rows."""
    worst = 0.0
    for e in fit.evals:
        ref = reference.loc[[(base, seed, fit.target, e["tier"], i) for i in e["ids"]]].to_numpy()
        worst = max(worst, float(np.abs(model.predict(e["X"]) - ref).max()))
    assert worst <= REFIT_TOL, f"{base} seed {seed} {fit.key()}: refit differs from R2 by {worst:.2e}"
    return worst


def interval_rows(fit, e, y_pred, lo, hi, method, base, seed, **cols):
    y = np.asarray(e["y"], dtype=float)
    rows = pd.DataFrame({"target": fit.target, "tier": e["tier"], "row_id": e["ids"], "y_true": y,
                         "y_pred": y_pred, "residual": y - y_pred, "lo": lo, "hi": hi,
                         "method": method, "alpha": ALPHA, **e["extra"], **cols})
    return rows.assign(half_width=(rows.hi - rows.lo) / 2, base=base, seed=seed)


def quantile(scores):
    return _conformal_quantile(scores, ALPHA)


def all_fits():
    mats = model_inputs()
    return [f for target in ("fc", "ff") for f in r2_fits(mats, target)]
