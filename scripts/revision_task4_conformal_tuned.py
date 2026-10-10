"""Reviewer comment 4: conformal sensitivity to tuned CatBoost.

Repeats the official conformal step exactly (same call as run.py: seed 42, same
folds, 25% group-wise calibration, fly-ash bands with pooled fallback, all
tiers). The only change is the CatBoost base model, which uses the values the
nested grid chose most often across the five outer folds instead of the
default pipeline. The tuned values are applied to every tier's CatBoost,
including the 12-feature model used for the Marani and Malik tiers.

Before running, the tuned values are checked against the official run's
per-fold selections, so a typo cannot slip through.

    python -m scripts.revision_task4_conformal_tuned --out runs/<new_folder>
"""

import argparse
import ast
import json
import platform
import subprocess
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from scripts.data_prep import load_training
from scripts.models import make_model_factory
from scripts.predict_tiers import predict_all_tiers, headline_coverage

TUNED = {
    "fc": {"depth": 6, "learning_rate": 0.1, "l2_leaf_reg": 1, "iterations": 500},
    "ff": {"depth": 4, "learning_rate": 0.1, "l2_leaf_reg": 1, "iterations": 500},
}


def modal_choice(official_dir, target):
    """Most frequent CatBoost setting across the official run's outer folds."""
    m = pd.read_csv(Path(official_dir) / "cv_metrics.csv")
    m = m[(m.target == target) & (m.algorithm == "CatBoost")
          & (m.split_mode == "group") & (m.size_config.str.lower() == "full")]
    counts = Counter(m.best_params.dropna())
    (best, n), = counts.most_common(1)
    ties = [p for p, c in counts.items() if c == n]
    params = {k.replace("model__", ""): v for k, v in ast.literal_eval(best).items()}
    return params, n, len(m), len(ties) > 1


def tuned_factory(target, seed):
    base = make_model_factory("CatBoost", random_state=seed)

    def factory(numeric_cols, categorical_cols):
        pipe = base(numeric_cols, categorical_cols)
        pipe.set_params(**{f"model__{k}": v for k, v in TUNED[target].items()})
        return pipe
    return factory


def tier_metrics(intervals):
    """Coverage, width and accuracy per tier, using the headline rule
    (OOD diagnostic rows excluded, as in the official coverage summary)."""
    df = intervals.copy()
    rows = []
    if "final_role" in df.columns:
        ood = df[df.final_role == "OOD_diagnostic"].dropna(subset=["y_true"])
        df = df[df.final_role.fillna("in_domain_headline") != "OOD_diagnostic"]
    else:
        ood = df.iloc[0:0]
    df = df.dropna(subset=["y_true"])

    def summarise(t, tier, g):
        y, p = g.y_true.to_numpy(), g.y_pred.to_numpy()
        return {"target": t, "tier": tier, "n": len(g),
                "coverage": ((g.y_true >= g.lo) & (g.y_true <= g.hi)).mean(),
                "mean_width": (g.hi - g.lo).mean(),
                "R2": r2_score(y, p) if len(g) > 1 else np.nan,
                "RMSE": float(np.sqrt(mean_squared_error(y, p))),
                "MAE": mean_absolute_error(y, p)}

    for (t, tier), g in df.groupby(["target", "tier"]):
        rows.append(summarise(t, tier, g))
    for (t, tier), g in ood.groupby(["target", "tier"]):
        rows.append(summarise(t, f"{tier}_OOD_diagnostic", g))
    return pd.DataFrame(rows)


def check_environment(official_dir, out_dir):
    """Record package versions and stop if scikit-learn differs from the
    official run: GroupKFold assigns groups to folds differently across
    versions, which would change the folds and make the comparison invalid."""
    import sklearn
    lines = [f"python: {platform.python_version()}", f"platform: {platform.platform()}"]
    for mod in ("sklearn", "numpy", "pandas", "catboost", "xgboost", "mapie"):
        try:
            lines.append(f"{mod}: {__import__(mod).__version__}")
        except Exception:
            lines.append(f"{mod}: not installed")
    (Path(out_dir) / "environment.txt").write_text("\n".join(lines) + "\n")

    env = Path(official_dir) / "environment.txt"
    if env.exists():
        official = next((l.split("==")[1].strip() for l in env.read_text().splitlines()
                         if l.lower().startswith("scikit-learn==")), None)
        if official and official != sklearn.__version__:
            raise RuntimeError(f"scikit-learn {sklearn.__version__} is installed but the "
                               f"official run used {official}; fold assignments would "
                               f"differ. Activate the rpc_ml_2026 environment.")


def git_state():
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"],
                                    capture_output=True, text=True).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except Exception as e:
        return {"error": str(e)}


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--official", default="runs/2026-07-31_142807_fc-ff")
    args = ap.parse_args()

    config = yaml.safe_load(open("config.yaml"))
    seed = config["seed"]
    official = Path(args.official)
    out = Path(args.out)

    chosen = json.loads((official / "conformal_models.json").read_text())
    if any(chosen.get(t) != "CatBoost" for t in ("fc", "ff")):
        raise RuntimeError(f"official conformal models were {chosen}, not CatBoost")

    modal_record = {}
    for target in ("fc", "ff"):
        params, n, total, tied = modal_choice(official, target)
        expected = {k: v for k, v in TUNED[target].items() if k != "iterations"}
        if params != expected or tied:
            raise RuntimeError(f"{target}: tuned values {expected} do not match the "
                               f"official modal choice {params} (tied={tied})")
        modal_record[target] = {"params": TUNED[target], "chosen_in_folds": f"{n}/{total}"}
        print(f"[{target}] tuned values confirmed against the official run "
              f"(chosen in {n} of {total} folds): {TUNED[target]}")

    out.mkdir(parents=True, exist_ok=False)
    check_environment(official, out)
    frames = []
    for target in ("fc", "ff"):
        df_train = load_training(target, verify=False)
        frames.append(predict_all_tiers(
            tuned_factory(target, seed), df_train, target,
            alpha=config["conformal"]["alpha"],
            calib_size=config["conformal"]["calib_size"],
            seed=seed, mondrian=True,
            fa_edges=tuple(config["conformal"].get("fa_edges", (15.0, 30.0)))))

    intervals = pd.concat(frames, ignore_index=True)
    intervals.to_csv(out / "predictions_intervals.csv", index=False)
    headline_coverage(intervals).to_csv(out / "coverage_summary.csv", index=False)

    official_intervals = pd.read_csv(official / "predictions_intervals.csv")
    new = tier_metrics(intervals).add_suffix("_tuned")
    old = tier_metrics(official_intervals).add_suffix("_official")
    comp = old.merge(new, left_on=["target_official", "tier_official"],
                     right_on=["target_tuned", "tier_tuned"], how="outer")
    comp = comp.rename(columns={"target_official": "target", "tier_official": "tier"})
    comp = comp.drop(columns=["target_tuned", "tier_tuned"])
    for m in ("coverage", "mean_width", "R2", "RMSE", "MAE"):
        comp[f"{m}_change"] = comp[f"{m}_tuned"] - comp[f"{m}_official"]
    order = ["target", "tier", "n_official", "n_tuned"]
    for m in ("coverage", "mean_width", "R2", "RMSE", "MAE"):
        order += [f"{m}_official", f"{m}_tuned", f"{m}_change"]
    comp = comp[order]
    comp.to_csv(out / "comparison_vs_official.csv", index=False)

    run_config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "purpose": "Reviewer comment 4: conformal sensitivity to tuned CatBoost",
        "official_run": str(official), "seed": seed,
        "alpha": config["conformal"]["alpha"],
        "calib_size": config["conformal"]["calib_size"],
        "fa_edges": config["conformal"].get("fa_edges"),
        "mondrian": True, "only_change": "CatBoost hyperparameters",
        "tuned_catboost": modal_record,
        "tuned_values_applied_to": "every tier, including the COMMON12 model "
                                   "used for Tier B Marani and Tier B-FS Malik",
        "git": git_state(), "python": platform.python_version(),
    }
    (out / "run_config.json").write_text(json.dumps(run_config, indent=2))

    pd.set_option("display.width", 200)
    print("\nOfficial vs tuned CatBoost:")
    show = comp[["target", "tier", "n_official", "coverage_official", "coverage_tuned",
                 "mean_width_official", "mean_width_tuned", "R2_official", "R2_tuned",
                 "RMSE_official", "RMSE_tuned"]]
    print(show.round(4).to_string(index=False))
    print(f"\nWrote outputs to {out}/")


if __name__ == "__main__":
    main()
