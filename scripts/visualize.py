"""
visualize.py  (M4 -- figures generated from the run output CSVs)
---------------------------------------------------------------
Every figure is generated FROM the committed output CSVs (cv_summary.csv,
predictions_intervals.csv) -- never from in-memory numbers -- so each figure
is reproducible from the run folder alone and matches the audited data
exactly (professor's rule: figures = png + the script that made them, no
screenshots).

Figures produced (per run folder, into figures/):
  1. leaderboard_<target>.png       ranked R2 with error bars (group/full)
  2. optimism_gap_<target>.png      dumbbell: group vs random R2 (FLAGSHIP)
  3. size_ablation_<target>.png     full vs nosize R2 (feature-level check)
  4. parity_<target>.png            predicted vs actual per external tier
  5. coverage_<target>.png          empirical coverage per tier vs 90% target
  6. interval_width_<target>.png    interval width distribution per tier

Design choices are deliberately plain and legible (no chartjunk): one idea
per figure, direct labels, a reference line where a target exists.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # headless: never needs a display
import matplotlib.pyplot as plt

# A restrained, consistent palette (colour-blind safe-ish; distinct in grey).
C_GROUP = "#1f4e78"   # deep blue  -> honest / group
C_RANDOM = "#c55a11"  # orange     -> leaky / random
C_ACCENT = "#2e7d32"  # green      -> targets / good
C_NEUTRAL = "#7f7f7f"
TARGET_LABEL = {"fc": "Compressive strength (fc)", "ff": "Flexural strength (ff)"}
UNIT = "MPa"

ALGO_ORDER = ["Ridge", "ElasticNet", "SVR", "MLP", "RandomForest", "ExtraTrees",
              "XGBoost", "LightGBM", "CatBoost", "Stack"]


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="both", alpha=0.15, linewidth=0.6)
    ax.tick_params(labelsize=9)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------- 1. leaderboard
def fig_leaderboard(summary, target, out_dir):
    d = summary[(summary.target == target) & (summary.split_mode == "group") &
                (summary.size_config == "full") & (summary.algorithm != "Stack")].copy()
    d = pd.concat([d, summary[(summary.target == target) &
                              (summary.split_mode == "group") &
                              (summary.size_config == "full") &
                              (summary.algorithm == "Stack")]], ignore_index=True)
    d = d.sort_values("R2_mean")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    y = np.arange(len(d))
    ax.barh(y, d.R2_mean, xerr=d.R2_sd, color=C_GROUP, alpha=0.85,
            error_kw=dict(ecolor=C_NEUTRAL, capsize=3, lw=1))
    ax.set_yticks(y); ax.set_yticklabels(d.algorithm)
    ax.set_xlabel("R²  (GroupKFold, mean ± SD across folds)")
    ax.set_title(f"{TARGET_LABEL[target]} — algorithm leaderboard (leakage-safe)")
    ax.set_xlim(min(0, d.R2_mean.min() - 0.05), 1.0)
    for yi, v in zip(y, d.R2_mean):
        ax.text(v + 0.01, yi, f"{v:.3f}", va="center", fontsize=8, color="#333")
    _style(ax)
    return _save(fig, out_dir / f"leaderboard_{target}.png")


# ---------------------------------------------------------------- 2. optimism gap
def fig_optimism_gap(summary, target, out_dir):
    g = summary[(summary.target == target) & (summary.split_mode == "group") &
                (summary.size_config == "full")].set_index("algorithm")["R2_mean"]
    r = summary[(summary.target == target) & (summary.split_mode == "random") &
                (summary.size_config == "full")].set_index("algorithm")["R2_mean"]
    algos = [a for a in ALGO_ORDER if a in g.index and a in r.index and
             pd.notna(g[a]) and pd.notna(r[a])]
    fig, ax = plt.subplots(figsize=(7, 4.8))
    y = np.arange(len(algos))
    for i, a in enumerate(algos):
        ax.plot([g[a], r[a]], [i, i], color=C_NEUTRAL, lw=1.4, zorder=1)
    ax.scatter([g[a] for a in algos], y, color=C_GROUP, s=55, zorder=2,
               label="GroupKFold (honest)")
    ax.scatter([r[a] for a in algos], y, color=C_RANDOM, s=55, zorder=2,
               label="Random split (leaky)")
    for i, a in enumerate(algos):
        gap = r[a] - g[a]
        ax.text(max(g[a], r[a]) + 0.008, i, f"+{gap:.3f}", va="center",
                fontsize=8, color=C_RANDOM)
    ax.set_yticks(y); ax.set_yticklabels(algos)
    ax.set_xlabel("R²  (full features)")
    ax.set_title(f"{TARGET_LABEL[target]} — optimism gap: random splitting inflates R²")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style(ax)
    return _save(fig, out_dir / f"optimism_gap_{target}.png")


# ---------------------------------------------------------------- 3. size ablation
def fig_size_ablation(summary, target, out_dir):
    f = summary[(summary.target == target) & (summary.split_mode == "group") &
                (summary.size_config == "full")].set_index("algorithm")["R2_mean"]
    n = summary[(summary.target == target) & (summary.split_mode == "group") &
                (summary.size_config == "nosize")].set_index("algorithm")["R2_mean"]
    algos = [a for a in ALGO_ORDER if a in f.index and a in n.index and
             pd.notna(f[a]) and pd.notna(n[a])]
    x = np.arange(len(algos)); w = 0.38
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    ax.bar(x - w/2, [f[a] for a in algos], w, label="FULL (with size features)",
           color=C_GROUP, alpha=0.85)
    ax.bar(x + w/2, [n[a] for a in algos], w, label="NO_SIZE (dropped)",
           color=C_ACCENT, alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(algos, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("R²  (GroupKFold)")
    ax.set_title(f"{TARGET_LABEL[target]} — size-feature ablation "
                 f"(near-equal bars ⇒ size is not a leakage shortcut)")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    return _save(fig, out_dir / f"size_ablation_{target}.png")


# ---------------------------------------------------------------- 4. parity
def fig_parity(intervals, target, out_dir):
    d = intervals[(intervals.target == target)].dropna(subset=["y_true"]).copy()
    if "final_role" in d.columns:
        d = d[d.final_role.fillna("h") != "OOD_diagnostic"]
    tiers = [t for t in d.tier.unique()]
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    colors = plt.cm.viridis(np.linspace(0.1, 0.85, len(tiers)))
    for t, c in zip(tiers, colors):
        s = d[d.tier == t]
        ax.scatter(s.y_true, s.y_pred, s=18, alpha=0.6, color=c,
                   label=f"{t} (n={len(s)})", edgecolors="none")
    lo = float(min(d.y_true.min(), d.y_pred.min()))
    hi = float(max(d.y_true.max(), d.y_pred.max()))
    ax.plot([lo, hi], [lo, hi], "--", color=C_NEUTRAL, lw=1, label="perfect")
    ax.set_xlabel(f"Measured {target} ({UNIT})")
    ax.set_ylabel(f"Predicted {target} ({UNIT})")
    ax.set_title(f"{TARGET_LABEL[target]} — predicted vs measured (external tiers)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.set_aspect("equal", adjustable="box")
    _style(ax)
    return _save(fig, out_dir / f"parity_{target}.png")


# ---------------------------------------------------------------- 5. coverage
def fig_coverage(intervals, target, out_dir, alpha=0.10):
    d = intervals[(intervals.target == target)].dropna(subset=["y_true"]).copy()
    is_ood = (d.final_role == "OOD_diagnostic") if "final_role" in d.columns else pd.Series(False, index=d.index)
    rows = []
    for tier in d.tier.unique():
        for ood_flag in (False, True):
            sub = d[(d.tier == tier) & (is_ood == ood_flag)]
            if len(sub) == 0:
                continue
            cov = ((sub.y_true >= sub.lo) & (sub.y_true <= sub.hi)).mean()
            rows.append((f"{tier}{' [OOD]' if ood_flag else ''}", cov, len(sub), ood_flag))
    rows.sort(key=lambda r: r[1])
    labels = [r[0] for r in rows]; covs = [r[1] for r in rows]
    cols = [C_NEUTRAL if r[3] else (C_ACCENT if 0.85 <= r[1] <= 0.95 else C_RANDOM) for r in rows]
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(rows) + 1.5))
    y = np.arange(len(rows))
    ax.barh(y, covs, color=cols, alpha=0.85)
    ax.axvline(1 - alpha, color=C_GROUP, ls="--", lw=1.2, label=f"target {1-alpha:.0%}")
    ax.axvspan(0.85, 0.95, color=C_ACCENT, alpha=0.08)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlim(0, 1.02); ax.set_xlabel("empirical coverage")
    for yi, (lab, cov, n, _) in zip(y, rows):
        ax.text(cov + 0.01, yi, f"{cov:.0%} (n={n})", va="center", fontsize=7.5)
    ax.set_title(f"{TARGET_LABEL[target]} — conformal coverage vs {1-alpha:.0%} target\n"
                 f"(grey = OOD diagnostic, no guarantee; green band = acceptance)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style(ax)
    return _save(fig, out_dir / f"coverage_{target}.png")


# ---------------------------------------------------------------- 6. interval width
def fig_interval_width(intervals, target, out_dir):
    d = intervals[(intervals.target == target)].copy()
    d["width"] = d.hi - d.lo
    if "final_role" in d.columns:
        d = d[d.final_role.fillna("h") != "OOD_diagnostic"]
    tiers = list(d.tier.unique())
    fig, ax = plt.subplots(figsize=(7, 4.2))
    data = [d[d.tier == t]["width"].values for t in tiers]
    bp = ax.boxplot(data, vert=True, patch_artist=True, widths=0.6,
                    medianprops=dict(color="black"))
    for patch in bp["boxes"]:
        patch.set(facecolor=C_GROUP, alpha=0.5)
    ax.set_xticks(range(1, len(tiers) + 1))
    ax.set_xticklabels(tiers, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel(f"interval width ({UNIT})")
    ax.set_title(f"{TARGET_LABEL[target]} — prediction-interval width by tier\n"
                 f"(wider = model is less certain there)")
    _style(ax)
    return _save(fig, out_dir / f"interval_width_{target}.png")


# ---------------------------------------------------------------- driver
def generate_all(run_dir, targets=("fc", "ff")):
    """Read the run folder's CSVs and emit every figure into run_dir/figures/."""
    run_dir = Path(run_dir)
    out_dir = run_dir / "figures"
    out_dir.mkdir(exist_ok=True)
    summary = pd.read_csv(run_dir / "cv_summary.csv")
    made = []
    has_intervals = (run_dir / "predictions_intervals.csv").exists()
    intervals = pd.read_csv(run_dir / "predictions_intervals.csv") if has_intervals else None

    for target in targets:
        if (summary.target == target).any():
            made.append(fig_leaderboard(summary, target, out_dir))
            if (summary.split_mode == "random").any():
                made.append(fig_optimism_gap(summary, target, out_dir))
            if (summary.size_config == "nosize").any():
                made.append(fig_size_ablation(summary, target, out_dir))
        if has_intervals and (intervals.target == target).any():
            made.append(fig_parity(intervals, target, out_dir))
            made.append(fig_coverage(intervals, target, out_dir))
            made.append(fig_interval_width(intervals, target, out_dir))
    return made


if __name__ == "__main__":
    import sys
    run = sys.argv[1] if len(sys.argv) > 1 else "."
    paths = generate_all(run)
    print(f"Generated {len(paths)} figures:")
    for p in paths:
        print("  ", p)
