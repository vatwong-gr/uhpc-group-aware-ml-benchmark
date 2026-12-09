"""TabPFN as an additional baseline (run r3_b4_tabpfn).

TabPFNRegressor with its default settings and random_state = repeat seed, in the
repeated benchmark of r2_part5_4: seeds 42-51, grouped and random arms with the
same seed, FULL, fc and ff. No tuning, no target transform; the inputs go through
the tree ensembles' preprocessing (one-hot categorical as numeric columns). The
folds must equal runs/r2_part5_4/fold_assignments.csv row for row. Any failed fold
stops the run. Runs in the TabPFN environment.

    python -m scripts.run_r3_b4_tabpfn --out runs/r3_b4_tabpfn --licence docs/tabpfn_licence.txt
"""

import argparse
import hashlib
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import tabpfn
import torch
from sklearn.pipeline import Pipeline
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion
from tabpfn.model_loading import ModelSource, get_cache_dir
from tabpfn.settings import settings as tabpfn_settings

from scripts import data_prep as dp
from scripts import models as M
from scripts.evaluate import run_benchmark, summarise
from scripts.r3_common import PROTOCOL, SEEDS, run_info, same_folds
from scripts.revision_provenance import record_environment, require_clean
from scripts.run_r2_part4 import OUTER, TARGETS
from scripts.run_r2_part5_4 import SPLIT_MODES, gap_table

R2_RUN = Path("runs/r2_part5_4")
NAME = "TabPFN"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checkpoint():
    """The default TabPFN-3.5 regressor weights: name, file and SHA-256 (stops if absent)."""
    version = tabpfn_settings.tabpfn.model_version
    assert version == ModelVersion.V3_5, f"default model is {version}, expected TabPFN-3.5; stopping"
    path = get_cache_dir() / ModelSource.get_v3_5().default_filename
    assert path.exists(), f"weights not found at {path}; stopping"
    return {"name": "TabPFN-3.5", "file": path.name, "sha256": sha256(path), "committed": False}


def tabpfn_pipeline(num, cat, seed, device):
    return Pipeline([("prep", M.make_preprocessor(num, cat, False)),
                     ("model", TabPFNRegressor(random_state=seed, device=device))])


def run_seed(frames, seed, device, preds):
    metrics, assigns, times = [], [], []
    for target in TARGETS:
        df = frames[target]
        groups = dp.get_groups(df, target).to_numpy()
        X, y, num, cat = dp.build_X_y(df.set_index("row_id"), target, "FULL")
        for mode in SPLIT_MODES:
            start, before = time.time(), len(preds)
            per_fold, fa = run_benchmark(
                X, y, groups, {NAME: (tabpfn_pipeline(num, cat, seed, device), {})}, target=target,
                split_mode=mode, size_config="FULL", n_splits=OUTER, tune=False, seed=seed,
                numeric_cols=num, categorical_cols=cat, predictions_out=preds, group_shuffle=True)
            failed = per_fold[per_fold.status != "OK"]
            if len(failed):
                raise SystemExit(f"[B4] {target}/{mode} seed {seed} failed: {failed.error.iloc[0]}\n"
                                 "Stopping. If this is out of GPU memory, rerun with --device cpu into a new "
                                 "folder and tell KUCSC.")
            for p in preds[before:]:
                p["seed"] = seed
            times.append({"seed": seed, "target": target, "split_mode": mode, "algorithm": NAME,
                          "seconds": round(time.time() - start, 1)})
            metrics.append(per_fold.assign(seed=seed))
            assigns.append(fa.assign(seed=seed))
    return metrics, assigns, times


def compare_with_r2(metrics, seeds):
    """TabPFN beside the ten algorithms of r2_part5_4: mean R2 per target and arm, and the gap."""
    r2 = pd.read_csv(R2_RUN / "cv_metrics.csv").query("seed in @seeds")
    both = pd.concat([r2, metrics], ignore_index=True)
    r2_mean = both.groupby(["target", "algorithm", "split_mode"]).R2.mean().unstack("split_mode")
    _, gap = gap_table(both)
    return (r2_mean.add_prefix("R2_mean_").reset_index()
            .merge(gap.rename(columns={"mean": "gap_mean", "std": "gap_std"})[
                ["target", "algorithm", "gap_mean", "gap_std"]])
            .sort_values(["target", "R2_mean_group"], ascending=[True, False]))


def device_info(device):
    info = {"device": device, "cuda_available": torch.cuda.is_available(), "torch_cuda": torch.version.cuda}
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        info.update(gpu=props.name, gpu_memory_gb=round(props.total_memory / 2**30, 2),
                    peak_memory_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--licence", required=True, help="saved text of the accepted TabPFN model licence")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    git = require_clean(args.allow_dirty)
    weights = checkpoint()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    record_environment(out)
    shutil.copy(args.licence, out / "tabpfn_licence.txt")
    started = time.time()
    print(f"[B4] device {args.device}, weights {weights['name']} ({weights['file']}, sha256 {weights['sha256'][:12]}...)")

    frames = {t: dp.load_training(t) for t in TARGETS}
    metrics, assigns, times, preds = [], [], [], []
    for seed in args.seeds:
        t0 = time.time()
        m, a, t = run_seed(frames, seed, args.device, preds)
        metrics += m; assigns += a; times += t
        folds = pd.concat(assigns, ignore_index=True).drop_duplicates()
        n, bad = same_folds(folds, R2_RUN / "fold_assignments.csv", folds.seed.unique())
        print(f"[B4] seed {seed}: {(time.time() - t0) / 60:.1f} min, folds vs R2: {bad} of {n} rows differ")
        assert bad == 0, "fold assignments differ from runs/r2_part5_4; stopping"

        all_m = pd.concat(metrics, ignore_index=True)
        all_m.to_csv(out / "cv_metrics.csv", index=False)
        folds.to_csv(out / "fold_assignments.csv", index=False)
        pd.DataFrame(preds).to_csv(out / "cv_predictions.csv", index=False)
        pd.DataFrame(times).to_csv(out / "timings.csv", index=False)

    pd.concat([summarise(all_m[all_m.seed == s]).assign(seed=s) for s in all_m.seed.unique()],
              ignore_index=True).to_csv(out / "cv_summary_by_seed.csv", index=False)
    gaps, over = gap_table(all_m)
    gaps.to_csv(out / "optimism_gap_by_seed.csv", index=False)
    over.to_csv(out / "optimism_gap_over_repeats.csv", index=False)
    compare = compare_with_r2(all_m, args.seeds)
    compare.to_csv(out / "compare_with_r2.csv", index=False)
    print(over.round(3).to_string(index=False))
    print(compare.round(3).to_string(index=False))

    defaults = TabPFNRegressor(random_state=args.seeds[0], device=args.device).get_params()
    run_config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "purpose": "R3 B4: TabPFN as an additional baseline (review point 9)",
        "protocol": PROTOCOL, "seeds": args.seeds, "targets": list(TARGETS),
        "outer": {"group": f"GroupKFold({OUTER}, shuffle=True, random_state=seed)",
                  "random": f"KFold({OUTER}, shuffle=True, random_state=seed)"},
        "model": "tabpfn.TabPFNRegressor, default settings; random_state = repeat seed; device as below",
        "tabpfn_version": tabpfn.__version__, "random_state": "repeat seed",
        "model_params": {k: str(v) for k, v in defaults.items() if k != "random_state"},
        "tuning": "none", "target_transform": "none", "features": "FULL",
        "inputs": "tree-ensemble preprocessing: numeric passthrough, one-hot categorical as numeric (reading 6)",
        "weights": weights,
        "licence": {"file": "tabpfn_licence.txt", "sha256": sha256(out / "tabpfn_licence.txt")},
        "fold_check": {"reference": str(R2_RUN / "fold_assignments.csv"), "rows_differing": 0},
        "device": device_info(args.device),
        "run": run_info(args.device),
        "minutes_total": round((time.time() - started) / 60, 1),
        "git": git,
    }
    (out / "run_config.json").write_text(json.dumps(run_config, indent=2, default=str))
    print(f"[B4] done in {run_config['minutes_total']} min -> {out}/")


if __name__ == "__main__":
    main()
