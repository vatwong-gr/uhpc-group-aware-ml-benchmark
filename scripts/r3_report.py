"""B6 reporting for the R3 interval methods, beside R2's standard intervals."""

from pathlib import Path

import numpy as np
import pandas as pd

from scripts import data_prep as dp
from scripts import r2_tiers as T

R2_RUN = Path("runs/r2_part5_2b")
KEY = ["target", "tier", "subset"]
B6_SETS = [("fc", "CV_indomain", "all"), ("ff", "CV_indomain", "all"),
           ("fc", "TierB_Marani", "all"), ("ff", "TierBFS_Malik", "in_domain_headline"),
           ("fc", "TierC_MSU_grade42.5", "all"), ("fc", "TierC_MSU_grade52.5", "all"),
           ("ff", "TierC_MSU_grade42.5", "all"), ("ff", "TierC_MSU_grade52.5", "all")]


def _widths(rows):
    """Width percentiles within a run, per reported set (B6 item 3)."""
    out = []
    for target, tier, subset, g in T._reported_sets(rows):
        w = g.hi - g.lo
        out.append({"target": target, "tier": tier, "subset": subset,
                    "width_p10": w.quantile(0.1), "width_p50": w.quantile(0.5), "width_p90": w.quantile(0.9)})
    return pd.DataFrame(out)


def per_run(rows):
    """Coverage summary of one base x seed run, with half-width and width spread."""
    s = T.summarise(rows).merge(_widths(rows), on=KEY)
    return s.assign(half_width=s.mean_width / 2)


def over_runs(by_run, by=()):
    """Median and range over runs (B6 items 1-4)."""
    g = by_run.groupby(list(by) + KEY, sort=False)
    s = g.agg(runs=("seed", "size"), n=("n", "first"),
              coverage_median=("coverage", "median"), coverage_min=("coverage", "min"),
              coverage_max=("coverage", "max"), covered_median=("covered", "median"),
              covered_min=("covered", "min"), covered_max=("covered", "max"),
              width_median=("mean_width", "median"), width_min=("mean_width", "min"),
              width_max=("mean_width", "max"), width_p10_median=("width_p10", "median"),
              width_p50_median=("width_p50", "median"), width_p90_median=("width_p90", "median"))
    s = s.reset_index()
    for c in ("median", "min", "max"):
        s[f"half_width_{c}"] = s[f"width_{c}"] / 2
    return s


def fly_ash(rows):
    """CV tier only: > 30 kg/m3 of fly ash against none, by row_id join (reading 10)."""
    fa = pd.concat([dp.load_training(t).set_index("row_id")["fly_ash_kg_m3"] for t in ("fc", "ff")])
    cv = rows[rows.tier == "CV_indomain"].copy()
    cv["fly_ash"] = fa.loc[cv.row_id].to_numpy()
    assert not ((cv.fly_ash > 0) & (cv.fly_ash <= 30)).any(), "a CV record has 0-30 kg/m3 of fly ash"
    cv["group"] = np.where(cv.fly_ash > 30, "fly_ash_over_30", "no_fly_ash")
    cv["covered"] = (cv.y_true >= cv.lo) & (cv.y_true <= cv.hi)
    cv["width"] = cv.hi - cv.lo
    per = cv.groupby(["method", "base", "seed", "target", "group"]).agg(
        n=("covered", "size"), coverage=("covered", "mean"), mean_width=("width", "mean")).reset_index()
    # clarification 5: median over runs of the within-run mean width, like the coverage medians
    summary = lambda by: per.groupby(by).agg(
        runs=("seed", "size"), n=("n", "first"), coverage_median=("coverage", "median"),
        coverage_min=("coverage", "min"), coverage_max=("coverage", "max"),
        width_median=("mean_width", "median")).reset_index()
    return per, summary(["method", "target", "group"]), summary(["method", "base", "target", "group"])


def standard_reference():
    """R2's standard intervals (5.2b), summarised the same way (reading 11)."""
    rows = pd.read_csv(R2_RUN / "predictions_intervals.csv")
    runs = [per_run(g).assign(base=b, seed=s) for (b, s), g in rows.groupby(["base", "seed"])]
    return rows, pd.concat(runs, ignore_index=True)


def b6_tables(method, rows, by_run):
    """The B6 comparison: the new method beside the standard intervals."""
    std_rows, std_runs = standard_reference()
    both = pd.concat([over_runs(by_run).assign(method=method),
                      over_runs(std_runs).assign(method="standard (R2 5.2b)")], ignore_index=True)
    keep = pd.MultiIndex.from_tuples(B6_SETS, names=KEY)
    main = both[both.set_index(KEY).index.isin(keep)]
    _, fa, fa_by_base = fly_ash(pd.concat([rows.assign(method=method),
                                           std_rows.assign(method="standard (R2 5.2b)")]))
    return both, main, fa, fa_by_base
