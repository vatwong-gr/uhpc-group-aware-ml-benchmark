"""Reviewer comment 10: Spearman correlation of the FULL input variables.

Writes, per target, the full correlation matrix (CSV), a heatmap (PDF + PNG),
and the list of pairs with |rho| > 0.6. Uses the flag-cleaned training rows
(618 fc / 316 ff) and the 24 FULL inputs exactly as the models received them.

    python -m scripts.revision_task2_correlation runs/<new_folder>
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from scripts import data_prep as dp
except ImportError:
    import data_prep as dp

THRESHOLD = 0.6


def correlation_for(target, out_dir):
    df = dp.load_training(target, verify=False)
    X = df[dp.FEATURE_CONFIGS["FULL"]]

    # Columns with a single value carry no rank information; report them
    # rather than letting them appear as blank rows.
    constant = [c for c in X.columns if X[c].nunique() <= 1]
    rho = X.drop(columns=constant).corr(method="spearman")
    rho.to_csv(out_dir / f"spearman_{target}.csv")

    pairs = []
    cols = list(rho.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = rho.loc[a, b]
            if abs(r) > THRESHOLD:
                pairs.append({"target": target, "var_1": a, "var_2": b,
                              "spearman_rho": round(float(r), 3)})
    pairs = pd.DataFrame(pairs, columns=["target", "var_1", "var_2", "spearman_rho"])
    if len(pairs):
        pairs = pairs.reindex(pairs.spearman_rho.abs().sort_values(ascending=False).index)
    pairs.to_csv(out_dir / f"spearman_pairs_above_{THRESHOLD}_{target}.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(rho.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90, fontsize=7)
    ax.set_yticklabels(cols, fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Spearman ρ")
    ax.set_title(f"Spearman correlation of FULL inputs — {target} "
                 f"(n = {len(df)})", fontsize=11)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"spearman_heatmap_{target}.{ext}", dpi=300,
                    bbox_inches="tight")
    plt.close(fig)
    return len(df), constant, pairs


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/revision_task2_correlation")
    out.mkdir(parents=True, exist_ok=True)
    for target in ("fc", "ff"):
        n, constant, pairs = correlation_for(target, out)
        print(f"\n{target}: {n} rows; constant columns excluded: {constant or 'none'}")
        print(f"pairs with |rho| > {THRESHOLD}: {len(pairs)}")
        if len(pairs):
            print(pairs.drop(columns="target").to_string(index=False))
