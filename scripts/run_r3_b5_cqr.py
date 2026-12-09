"""Conformalised quantile regression (Romano et al., 2019; run r3_b5_cqr).

For each fit of r2_part5_2b (three base models, split seeds 42-51) the point model is
refitted from its saved tuned settings and checked against that run. Lower and upper
quantile models (0.05, 0.95) keep the same tuned settings with only the loss
changed, random_state 42. Crossed quantiles are sorted, and counted separately
on the calibration and evaluation records. Scores E = max(qlo - y, y - qhi) on
the calibration part give Qhat; the interval is [qlo - Qhat, qhi + Qhat].
Needs the package quantile-forest (version in runs/r3_b5_cqr/environment.txt).

    python -m scripts.run_r3_b5_cqr --out runs/r3_b5_cqr
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from quantile_forest import ExtraTreesQuantileRegressor
from sklearn.base import clone

from scripts import r3_intervals as R
from scripts import r3_report as REP
from scripts.r3_common import PROTOCOL, SEEDS, run_info
from scripts.revision_provenance import record_environment, require_clean
from scripts.run_r2_part4 import SEED

METHOD = "cqr"
LEVELS = (0.05, 0.95)


def quantile_models(base, pipe):
    """Fitted-ready (lower, upper) pipelines: tuned settings, only the loss changed."""
    if base == "CatBoost":
        return [clone(pipe).set_params(model__loss_function=f"Quantile:alpha={q}") for q in LEVELS]
    if base == "XGBoost":
        return [clone(pipe).set_params(model__objective="reg:quantileerror", model__quantile_alpha=q)
                for q in LEVELS]
    et = pipe.named_steps["model"]
    forest = ExtraTreesQuantileRegressor(
        n_estimators=et.n_estimators, max_depth=et.max_depth, min_samples_leaf=et.min_samples_leaf,
        default_quantiles=list(LEVELS), random_state=SEED, n_jobs=-1)
    return [clone(pipe).set_params(model=forest)]   # one forest gives both quantiles


def predict_band(models, X):
    """(qlo, qhi, crossed): the two quantile predictions, sorted where they cross."""
    if len(models) == 1:
        lo, hi = models[0].predict(X).T
    else:
        lo, hi = models[0].predict(X), models[1].predict(X)
    crossed = lo > hi
    return np.minimum(lo, hi), np.maximum(lo, hi), crossed


def cqr(fit, base, seed, params, reference):
    pipe = R.tuned_pipeline(base, fit.X, params)
    proper, calib = R.split(fit, seed)
    Xp, yp = fit.X.iloc[proper], fit.y.iloc[proper]
    point = clone(pipe).fit(Xp, yp)
    refit_diff = R.check_refit(point, fit, base, seed, reference)
    models = [m.fit(Xp, yp) for m in quantile_models(base, pipe)]

    Xc, yc = fit.X.iloc[calib], fit.y.iloc[calib].to_numpy(dtype=float)
    lo_c, hi_c, crossed_c = predict_band(models, Xc)
    qhat = R.quantile(np.maximum(lo_c - yc, yc - hi_c))

    rows, crossed_eval, n_eval = [], 0, 0
    for e in fit.evals:
        lo, hi, crossed = predict_band(models, e["X"])
        rows.append(R.interval_rows(fit, e, point.predict(e["X"]), lo - qhat, hi + qhat, METHOD, base, seed,
                                    q_lo=lo, q_hi=hi, crossed=crossed, qhat=qhat))
        crossed_eval += int(crossed.sum())
        n_eval += len(crossed)
    info = {"target": fit.target, "model": fit.model, "outer_fold": fit.outer_fold,
            "best_params": str(params), "n_proper": len(proper), "n_calib": len(calib), "qhat": qhat,
            "crossed_calib": int(crossed_c.sum()), "crossed_eval": crossed_eval, "n_eval": n_eval,
            "refit_max_abs_diff": refit_diff, "base": base, "seed": seed}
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
                r, info = cqr(fit, base, seed, settings[(base, seed, *fit.key())], reference)
                run_rows += r
                infos.append(info)
            run_rows = pd.concat(run_rows, ignore_index=True)
            rows.append(run_rows)
            runs.append(REP.per_run(run_rows).assign(base=base, seed=seed))
            times.append({"base": base, "seed": seed, "seconds": round(time.time() - t0, 1)})
            recent = infos[-len(fits):]
            print(f"[B5] {base} seed {seed}: {times[-1]['seconds']} s, largest refit diff "
                  f"{max(i['refit_max_abs_diff'] for i in recent):.1e}, crossed calib "
                  f"{sum(i['crossed_calib'] for i in recent)} / eval {sum(i['crossed_eval'] for i in recent)}")

            pd.concat(rows, ignore_index=True).to_csv(out / "predictions_intervals.csv", index=False)
            pd.DataFrame(infos).to_csv(out / "conformal_fits.csv", index=False)
            pd.concat(runs, ignore_index=True).to_csv(out / "coverage_by_seed.csv", index=False)
            pd.DataFrame(times).to_csv(out / "timings.csv", index=False)

    rows, by_run, fits_df = pd.concat(rows, ignore_index=True), pd.concat(runs, ignore_index=True), pd.DataFrame(infos)
    REP.over_runs(by_run).to_csv(out / "coverage_over_runs.csv", index=False)
    REP.over_runs(by_run, by=["base"]).to_csv(out / "coverage_over_runs_by_base.csv", index=False)
    both, main_sets, fly, fly_by_base = REP.b6_tables(METHOD, rows, by_run)
    both.to_csv(out / "b6_comparison_all_sets.csv", index=False)
    main_sets.to_csv(out / "b6_comparison.csv", index=False)
    fly.to_csv(out / "b6_fly_ash_cv_tier.csv", index=False)
    fly_by_base.to_csv(out / "b6_fly_ash_cv_tier_by_base.csv", index=False)
    crossing = (fits_df.groupby(["base", "target", "model"])[["crossed_calib", "n_calib", "crossed_eval", "n_eval"]]
                .sum().reset_index())
    crossing.to_csv(out / "quantile_crossing.csv", index=False)
    print(main_sets[["method"] + REP.KEY + ["coverage_median", "coverage_min", "coverage_max",
                                           "width_median", "covered_median"]].round(3).to_string(index=False))
    print(crossing.to_string(index=False))

    run_config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "purpose": "R3 B5: conformalised quantile regression (review point 5)",
        "protocol": PROTOCOL, "bases": args.bases, "seeds": args.seeds, "quantile_levels": list(LEVELS),
        "tuned_settings": f"{R.R2_RUN}/conformal_fits.csv, refitted without grid search",
        "refit_check": {"reference": f"{R.R2_RUN}/predictions_intervals.csv", "tolerance": R.REFIT_TOL,
                        "largest_abs_diff": float(fits_df.refit_max_abs_diff.max())},
        "quantile_models": {
            "CatBoost": "tuned settings, 500 iterations, loss_function Quantile:alpha=q, one model per level",
            "XGBoost": "tuned settings, 500 trees, objective reg:quantileerror, quantile_alpha=q, n_jobs 4, "
                       "one model per level",
            "ExtraTrees": "quantile_forest.ExtraTreesQuantileRegressor, n_estimators 400, tuned max_depth and "
                          "min_samples_leaf, default_quantiles [0.05, 0.95], one forest for both levels, "
                          "default interpolation",
            "random_state": SEED, "inputs": "the base pipeline's preprocessing (one-hot categorical)"},
        "calibration": {"split": "group_safe_calibration_split, calib_size 0.25, split seed", "alpha": 0.10,
                        "quantile": "ceil((n+1)(1-alpha))/n, method higher"},
        "score": "E = max(qlo - y, y - qhi)", "interval": "[qlo - Qhat, qhi + Qhat]",
        "crossing": "sorted where qlo > qhi; counted on calibration and evaluation records separately",
        "y_pred": "the refitted point model (used for R2 / RMSE / MAE and the refit check)",
        "out_of_fold_step": "none (clarification 3)",
        "standard_reference": f"{REP.R2_RUN} predictions_intervals.csv, unchanged (reading 11)",
        "fly_ash_groups": "CV tier, joined by row_id: > 30 kg/m3 vs none (reading 10)",
        "clarifications": R.CLARIFICATIONS,
        "run": run_info("cpu"),
        "minutes_total": round((time.time() - started) / 60, 1),
        "git": git,
    }
    (out / "run_config.json").write_text(json.dumps(run_config, indent=2, default=str))
    print(f"[B5] done in {run_config['minutes_total']} min -> {out}/")


if __name__ == "__main__":
    main()
