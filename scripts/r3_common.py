"""Shared pieces of the R3 runs (protocol PROTOCOL_R3_points5_9.md)."""

import os
import platform
from importlib import metadata

import pandas as pd

PROTOCOL = "PROTOCOL_R3_points5_9.md (17 Nov 2026), readings B10.1-11 and the clarifications of 17 Nov"
SEEDS = tuple(range(42, 52))
PACKAGES = ("scikit-learn", "numpy", "pandas", "scipy", "xgboost", "lightgbm", "catboost",
            "quantile-forest", "torch", "tabpfn")


def run_info(device="cpu"):
    """Versions, device and thread counts for run_config.json (B10 reading 1)."""
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": versions, "device": device, "cpu_threads": os.cpu_count()}


def same_folds(new, reference_file, seeds):
    """Row-for-row comparison of fold assignments with an R2 run (B0 item 4)."""
    key = ["seed", "target", "split_mode", "row_id"]
    ref = pd.read_csv(reference_file)
    ref = ref[ref.seed.isin(seeds)]
    both = new[key + ["group_id", "outer_fold"]].merge(
        ref[key + ["group_id", "outer_fold"]], on=key, how="outer", suffixes=("", "_r2"), indicator=True)
    mismatched = both[(both._merge != "both") | (both.outer_fold != both.outer_fold_r2)
                      | (both.group_id != both.group_id_r2)]
    return len(both), len(mismatched)
