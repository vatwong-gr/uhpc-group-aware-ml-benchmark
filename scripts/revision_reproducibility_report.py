"""Reproducibility details for the revision, read from the code and the
reference run (runs/2026-07-31_142807_fc-ff) rather than typed by hand.

  A      search spaces, grid sizes, number of fits, selected values per outer
         fold, and seeds, for every algorithm
  B      the exact input features the fitted models used, raw and encoded,
         including whether cement strength grade is among them
  Task 3 the parameters of the CatBoost model the conformal and external-tier
         step actually built, next to the tuned values

No model is trained for the report except one Ridge fit, used only to count the
encoded input columns.

    python -m scripts.revision_reproducibility_report --out runs/<new_folder>
"""

import argparse
import ast
import json
import math
import platform
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

from scripts.revision_provenance import require_clean
from scripts import data_prep as dp
from scripts.models import get_algorithms, make_model_factory

# Read from evaluate.py: the stacking ensemble is fitted directly in each outer
# fold; its search space is defined in models.py but no grid search is run.
UNTUNED = {"Stack": "fitted per outer fold without grid search; search space unused"}


def grid_size(space):
    if not space:
        return 0
    if isinstance(space, list):
        return sum(grid_size(s) for s in space)
    return math.prod(len(v) for v in space.values())


def report_a(algos, official, seed, outer, inner):
    rows = []
    for name, (pipe, space) in algos.items():
        model = pipe.named_steps["model"]
        rs = model.get_params().get("random_state", "n/a (deterministic)")
        size = grid_size(space)
        tuned = name not in UNTUNED and size > 0
        rows.append({
            "algorithm": name,
            "search_space": json.dumps({k.replace("model__", ""): list(v)
                                        for k, v in (space or {}).items()}, default=str),
            "grid_size": size if tuned else 0,
            "inner_fits_per_outer_fold": size * inner if tuned else 0,
            "total_fits_per_target": outer * (size * inner + 1) if tuned else outer,
            "model_random_state": rs,
            "note": UNTUNED.get(name, "exhaustive grid search"),
        })
    spaces = pd.DataFrame(rows)

    m = pd.read_csv(Path(official) / "cv_metrics.csv")
    m = m[(m.split_mode == "group") & (m.size_config.str.lower() == "full")
          & (m.status == "OK")]
    per_fold = m[["target", "algorithm", "outer_fold", "best_params"]].sort_values(
        ["target", "algorithm", "outer_fold"])

    modal = []
    for (t, a), g in per_fold.groupby(["target", "algorithm"]):
        counts = Counter(g.best_params.dropna())
        if not counts:
            modal.append({"target": t, "algorithm": a, "modal_params": "not tuned",
                          "chosen_in_folds": "", "tied": False})
            continue
        (best, n), = counts.most_common(1)
        try:
            shown = json.dumps({k.replace("model__", ""): v
                                for k, v in ast.literal_eval(best).items()})
        except (ValueError, SyntaxError):
            shown = best          # recorded as text, e.g. the untuned stack
        modal.append({"target": t, "algorithm": a, "modal_params": shown,
                      "chosen_in_folds": f"{n}/{len(g)}",
                      "tied": sum(c == n for c in counts.values()) > 1})
    return spaces, per_fold, pd.DataFrame(modal)


def report_b(seed):
    rows, encoded = [], {}
    for target in ("fc", "ff"):
        df = dp.load_training(target, verify=False)
        X, y, nums, cats = dp.build_X_y(df.set_index("row_id"), target, "FULL")
        pipe, _ = get_algorithms(nums, cats, random_state=seed)["Ridge"]
        names = pipe.named_steps["prep"].fit(X, y).get_feature_names_out()
        encoded[target] = {"raw": X.shape[1], "numeric": len(nums),
                           "categorical": len(cats), "encoded": len(names)}
        for col in X.columns:
            rows.append({"target": target, "feature": col,
                         "type": "categorical" if col in cats else "numeric",
                         "levels": (sorted(X[col].unique().tolist())
                                    if col in cats else "")})
    features = pd.DataFrame(rows)
    return features, encoded


def report_task3(official, seed):
    df = dp.load_training("fc", verify=False)
    X, y, nums, cats = dp.build_X_y(df.set_index("row_id"), "fc", "FULL")
    model = make_model_factory("CatBoost", random_state=seed)(nums, cats).named_steps["model"]
    params = model.get_params()
    rows = []
    for k in ("iterations", "depth", "learning_rate", "l2_leaf_reg", "random_state"):
        v = params.get(k)
        rows.append({"parameter": k,
                     "used_by_conformal_and_external_tiers":
                         v if v is not None else "not set (CatBoost library default)"})
    callers = {}
    for script in ("run.py", "scripts/shap_analysis.py"):
        path = Path(script)
        callers[script] = ("make_model_factory" in path.read_text()) if path.exists() else None
    return pd.DataFrame(rows), callers


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--official", default="runs/2026-07-31_142807_fc-ff")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    config = yaml.safe_load(open("config.yaml"))
    seed, outer, inner = config["seed"], config["cv"]["outer_folds"], config["cv"]["inner_folds"]
    out = Path(args.out)
    git = require_clean(args.allow_dirty)
    out.mkdir(parents=True, exist_ok=False)

    df = dp.load_training("fc", verify=False)
    X, y, nums, cats = dp.build_X_y(df.set_index("row_id"), "fc", "FULL")
    algos = get_algorithms(nums, cats, random_state=seed)

    spaces, per_fold, modal = report_a(algos, args.official, seed, outer, inner)
    spaces.to_csv(out / "A_search_spaces.csv", index=False)
    per_fold.to_csv(out / "A_selected_params_per_fold.csv", index=False)
    modal.to_csv(out / "A_modal_selection.csv", index=False)

    features, encoded = report_b(seed)
    features.to_csv(out / "B_input_features.csv", index=False)

    task3, callers = report_task3(args.official, seed)
    task3.to_csv(out / "task3_conformal_catboost_params.csv", index=False)

    grade_used = "cement_strength_mpa" in dp.FEATURE_CONFIGS["FULL"]
    seeds = {
        "config_seed": seed,
        "model_random_state": "set to the config seed for every model that has one",
        "outer_and_inner_GroupKFold": "no shuffling, so no seed",
        "random_split_arm": f"KFold(shuffle=True, random_state={seed})",
        "conformal_calibration_split": f"seed {seed}",
    }
    run_config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "purpose": "ML01 revision: reproducibility details (A), input features (B), "
                   "conformal model parameters (task 3)",
        "official_run": args.official,
        "tuning": {"strategy": "exhaustive grid search (GridSearchCV)",
                   "inner_cv": f"GroupKFold({inner}) on the same mixture groups",
                   "outer_cv": f"GroupKFold({outer})", "scoring": "RMSE",
                   "refit": "best setting refit on the full outer-training fold"},
        "seeds": seeds,
        "input_counts": encoded,
        "cement_strength_grade_is_an_input": grade_used,
        "scripts_building_models_with_make_model_factory": callers,
        "git": git, "python": platform.python_version(),
    }
    (out / "run_config.json").write_text(json.dumps(run_config, indent=2, default=str))

    pd.set_option("display.width", 220, "display.max_colwidth", 90)
    print("A. Search spaces")
    print(spaces[["algorithm", "grid_size", "total_fits_per_target",
                  "model_random_state", "note"]].to_string(index=False))
    print("\nA. Most frequent selection (official run, group split, FULL)")
    print(modal.to_string(index=False))
    print("\nB. Input counts:", json.dumps(encoded))
    print("   cement strength grade is an input:", grade_used)
    print("\nTask 3. CatBoost as built for the conformal and external-tier step")
    print(task3.to_string(index=False))
    print("   built with make_model_factory in:", callers)
    print(f"\nWrote outputs to {out}/")


if __name__ == "__main__":
    main()
