"""Reviewer comment 10: Spearman correlation of the FULL input variables.

Writes, per target, the full correlation matrix (CSV), a heatmap (PDF + PNG),
and the list of pairs with |rho| > 0.6. Uses the flag-cleaned training rows
(618 fc / 316 ff) and the 24 FULL inputs exactly as the models received them.

    python -m scripts.revision_task2_correlation runs/<new_folder>
"""

import json
import platform
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts import data_prep as dp
from scripts.revision_provenance import require_clean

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
    allow_dirty = "--allow-dirty" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--allow-dirty"]
    out = Path(args[0] if args else "runs/revision_task2_correlation")
    git = require_clean(allow_dirty)
    out.mkdir(parents=True, exist_ok=False)
    summary = {}
    for target in ("fc", "ff"):
        n, constant, pairs = correlation_for(target, out)
        summary[target] = {"rows": n, "constant_columns_excluded": constant,
                           "pairs_above_threshold": len(pairs)}
        print(f"\n{target}: {n} rows; constant columns excluded: {constant or 'none'}")
        print(f"pairs with |rho| > {THRESHOLD}: {len(pairs)}")
        if len(pairs):
            print(pairs.drop(columns="target").to_string(index=False))
    run_config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "purpose": "Reviewer comment 10: Spearman correlation of FULL inputs",
        "method": "Spearman, flag-cleaned training rows, 24 FULL inputs",
        "threshold_abs_rho": THRESHOLD, "summary": summary,
        "git": git, "python": platform.python_version(),
    }
    (out / "run_config.json").write_text(json.dumps(run_config, indent=2))
    print(f"\nWrote outputs to {out}/")
