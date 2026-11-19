"""R3 B3 (review point 5): normalised-score split conformal.

For each R2 fit (three base models, split seeds 42-51) the base model is refitted
from its saved tuned settings on the proper-training part and checked against
R2. A difficulty model sigma(x) is fitted on the out-of-fold absolute residuals
of the base model (unshuffled GroupKFold(5) inside the proper-training part,
same tuned settings), floored at the 5th percentile of its proper-training
predictions. Scores |y - yhat| / sigma on the calibration part give qhat, and the
interval is yhat +/- qhat * sigma. Every ExtraTrees estimator (base regressor and
sigma) runs with n_jobs = 1 so that sigma repeats exactly (clarification 6).

    python -m scripts.run_r3_b3_normalised --out runs/r3_b3_normalised_nj1
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

from scripts import r3_intervals as R
from scripts import r3_report as REP
from scripts.r3_common import PROTOCOL, SEEDS, run_info
from scripts.revision_provenance import record_environment, require_clean

METHOD = "split_conformal_normalised"
DIFFICULTY = {"n_estimators": 500, "min_samples_leaf": 5, "n_jobs": 1}
OOF_FOLDS = 5
FLOOR_PCT = 5


def oof_abs_residuals(pipe, X, y, groups):
    resid = np.empty(len(y))
    for tr, te in GroupKFold(n_splits=OOF_FOLDS).split(X, y, groups):
        m = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        resid[te] = np.abs(y.iloc[te].to_numpy(dtype=float) - m.predict(X.iloc[te]))
    return resid


def normalised(fit, base, seed, params, reference):
    pipe = R.tuned_pipeline(base, fit.X, params)
    if base == "ExtraTrees":
        pipe.set_params(model__n_jobs=1)
    proper, calib = R.split(fit, seed)
    Xp, yp, gp = fit.X.iloc[proper], fit.y.iloc[proper], fit.groups[proper]
    model = clone(pipe).fit(Xp, yp)
    refit_diff = R.check_refit(model, fit, base, seed, reference)

    prep = model.named_steps["prep"]
    difficulty = ExtraTreesRegressor(random_state=seed, **DIFFICULTY)
    difficulty.fit(prep.transform(Xp), oof_abs_residuals(pipe, Xp, yp, gp))
    floor = float(np.percentile(difficulty.predict(prep.transform(Xp)), FLOOR_PCT))
    sigma = lambda X: np.maximum(difficulty.predict(prep.transform(X)), floor)

    Xc, yc = fit.X.iloc[calib], fit.y.iloc[calib].to_numpy(dtype=float)
    qhat = R.quantile(np.abs(yc - model.predict(Xc)) / sigma(Xc))

    rows = []
    for e in fit.evals:
        y_pred, s = model.predict(e["X"]), sigma(e["X"])
        rows.append(R.interval_rows(fit, e, y_pred, y_pred - qhat * s, y_pred + qhat * s, METHOD,
                                    base, seed, sigma=s, qhat=qhat))
    info = {"target": fit.target, "model": fit.model, "outer_fold": fit.outer_fold,
            "best_params": str(params), "n_proper": len(proper), "n_calib": len(calib),
            "qhat": qhat, "sigma_floor_q05": floor, "refit_max_abs_diff": refit_diff,
            "base": base, "seed": seed}
    return rows, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bases", nargs="+", default=list(R.BASES))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    git = require_clean(args.allow_dirty)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    record_environment(out)
    started = time.time()

    fits, settings, reference = R.all_fits(), R.tuned_settings(), R.r2_predictions()
    rows, infos, runs, times = [], [], [], []
    for base in args.bases:
        for seed in args.seeds:
            t0, run_rows = time.time(), []
            for fit in fits:
                r, info = normalised(fit, base, seed, settings[(base, seed, *fit.key())], reference)
                run_rows += r
                infos.append(info)
            run_rows = pd.concat(run_rows, ignore_index=True)
            rows.append(run_rows)
            runs.append(REP.per_run(run_rows).assign(base=base, seed=seed))
            times.append({"base": base, "seed": seed, "seconds": round(time.time() - t0, 1)})
            print(f"[B3] {base} seed {seed}: {times[-1]['seconds']} s, "
                  f"largest refit diff {max(i['refit_max_abs_diff'] for i in infos[-len(fits):]):.1e}")

            pd.concat(rows, ignore_index=True).to_csv(out / "predictions_intervals.csv", index=False)
            pd.DataFrame(infos).to_csv(out / "conformal_fits.csv", index=False)
            pd.concat(runs, ignore_index=True).to_csv(out / "coverage_by_seed.csv", index=False)
            pd.DataFrame(times).to_csv(out / "timings.csv", index=False)

    rows, by_run = pd.concat(rows, ignore_index=True), pd.concat(runs, ignore_index=True)
    REP.over_runs(by_run).to_csv(out / "coverage_over_runs.csv", index=False)
    REP.over_runs(by_run, by=["base"]).to_csv(out / "coverage_over_runs_by_base.csv", index=False)
    both, main_sets, fly, fly_by_base = REP.b6_tables(METHOD, rows, by_run)
    both.to_csv(out / "b6_comparison_all_sets.csv", index=False)
    main_sets.to_csv(out / "b6_comparison.csv", index=False)
    fly.to_csv(out / "b6_fly_ash_cv_tier.csv", index=False)
    fly_by_base.to_csv(out / "b6_fly_ash_cv_tier_by_base.csv", index=False)
    print(main_sets[["method"] + REP.KEY + ["coverage_median", "coverage_min", "coverage_max",
                                           "width_median", "covered_median"]].round(3).to_string(index=False))

    run_config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "purpose": "R3 B3: normalised-score split conformal (review point 5)",
        "protocol": PROTOCOL, "bases": args.bases, "seeds": args.seeds,
        "tuned_settings": f"{R.R2_RUN}/conformal_fits.csv, refitted without grid search",
        "refit_check": {"reference": f"{R.R2_RUN}/predictions_intervals.csv", "tolerance": R.REFIT_TOL,
                        "largest_abs_diff": float(max(i["refit_max_abs_diff"] for i in infos))},
        "calibration": {"split": "group_safe_calibration_split, calib_size 0.25, split seed", "alpha": 0.10,
                        "quantile": "ceil((n+1)(1-alpha))/n, method higher"},
        "difficulty_model": {"estimator": "ExtraTreesRegressor", **DIFFICULTY, "random_state": "split seed",
                             "target": f"|out-of-fold residual|, unshuffled GroupKFold({OOF_FOLDS}) on the "
                                       "exact-composition groups of the proper-training part, tuned settings "
                                       "of the same R2 fit (reading 5)",
                             "inputs": "the base pipeline's fitted preprocessed matrix (reading 3)",
                             "floor": f"{FLOOR_PCT}th percentile of its predictions on the proper-training "
                                      "records (reading 2)"},
        "extratrees_n_jobs": "1 for the base regressor, its out-of-fold clones and sigma (clarification 6)",
        "score": "|y - yhat| / sigma(x)", "interval": "yhat +/- qhat * sigma(x)",
        "standard_reference": f"{REP.R2_RUN} predictions_intervals.csv, unchanged (reading 11)",
        "fly_ash_groups": "CV tier, joined by row_id: > 30 kg/m3 vs none (reading 10)",
        "clarifications": R.CLARIFICATIONS,
        "run": run_info("cpu"),
        "minutes_total": round((time.time() - started) / 60, 1),
        "git": git,
    }
    (out / "run_config.json").write_text(json.dumps(run_config, indent=2, default=str))
    print(f"[B3] done in {run_config['minutes_total']} min -> {out}/")


if __name__ == "__main__":
    main()
