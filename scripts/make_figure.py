"""
make_figure.py  (M4 -- per-figure generation CLI)
-------------------------------------------------
The manuscript requires each figure to be reproducible by its own generating
script/command (professor: "commit the generating script per figure"). Rather
than duplicate code into 19 near-identical files, this single CLI regenerates
any ONE named figure (or all) from a run folder, calling the corresponding
function in visualize.py. Every figure therefore has an explicit, committed,
re-runnable command, and there is exactly one implementation to audit.

Usage:
    python scripts/make_figure.py <run_dir> <figure_name>
    python scripts/make_figure.py <run_dir> all

Figure names:
    leaderboard_fc      leaderboard_ff
    optimism_gap_fc     optimism_gap_ff
    size_ablation_fc    size_ablation_ff
    parity_fc           parity_fs_ff
    coverage_fc         coverage_ff
    interval_width_fc   interval_width_ff
    intervals_fc        intervals_ff
    msu_fc              msu_ff
    ood_ff
    shap_2panel
    sens_mor_ff
"""

import sys
from pathlib import Path
import pandas as pd

from scripts import visualize as V


def _load(run_dir):
    run_dir = Path(run_dir)
    summary = pd.read_csv(run_dir / "cv_summary.csv")
    ip = run_dir / "predictions_intervals.csv"
    intervals = pd.read_csv(ip) if ip.exists() else None
    out_dir = run_dir / "figures"; out_dir.mkdir(exist_ok=True)
    return run_dir, summary, intervals, out_dir


# name -> callable(run_dir, summary, intervals, out_dir)
def _dispatch(name, run_dir, summary, intervals, out_dir):
    t = "fc" if name.endswith("_fc") else ("ff" if name.endswith("_ff") else None)
    if name.startswith("leaderboard"):
        return V.fig_leaderboard(summary, t, out_dir)
    if name.startswith("optimism_gap"):
        return V.fig_optimism_gap(summary, t, out_dir)
    if name.startswith("size_ablation"):
        return V.fig_size_ablation(summary, t, out_dir)
    if name.startswith("parity"):
        return V.fig_parity(intervals, "fc" if "fc" in name else "ff", out_dir)
    if name.startswith("coverage"):
        return V.fig_coverage(intervals, t, out_dir)
    if name.startswith("interval_width"):
        return V.fig_interval_width(intervals, t, out_dir)
    if name.startswith("intervals"):
        tier = "TierB_Marani" if t == "fc" else "TierBFS_Malik"
        return V.fig_intervals(intervals, t, out_dir, tier=tier)
    if name.startswith("msu"):
        return V.fig_msu(intervals, t, out_dir)
    if name.startswith("ood"):
        return V.fig_ood(intervals, "ff", out_dir)
    if name == "shap_2panel":
        return V.fig_shap_2panel(run_dir, out_dir)
    if name == "sens_mor_ff":
        return V.fig_sens_mor(run_dir, out_dir)
    raise SystemExit(f"unknown figure: {name}")


def main():
    if len(sys.argv) < 3:
        print(__doc__); raise SystemExit(1)
    run_dir_arg, name = sys.argv[1], sys.argv[2]
    run_dir, summary, intervals, out_dir = _load(run_dir_arg)
    if name == "all":
        made = V.generate_all(run_dir)
        print(f"generated {len(made)} figures in {out_dir}")
    else:
        p = _dispatch(name, run_dir, summary, intervals, out_dir)
        print(f"wrote {p}" if p else f"{name}: no data, skipped")


if __name__ == "__main__":
    main()
