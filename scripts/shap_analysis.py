"""
shap_analysis.py  (feature importance via SHAP)
-----------------------------------------------------
Explains WHICH mix variables drive the model's predictions, as the
article's "SHAP sanity check" (does the model rely on physically
sensible features, e.g. w/b, age, silica fume -- not on artefacts?).

Design:
  - Refit the chosen best model on the FULL flag-cleaned training data for
    a target (same model the conformal export used).
  - Use shap.TreeExplainer for the tree/boosting winners (fast, exact for
    trees). For non-tree models we fall back to a model-agnostic explainer
    on a background sample, clearly recorded.
  - Emit: feature_importance_<target>.csv (mean |SHAP| per feature, ranked)
          shap_beeswarm_<target>.png (distribution of per-feature effects)
          shap_bar_<target>.png      (ranked mean |SHAP|)
  - All outputs land in the run folder so they are reproducible from it.

SHAP values are computed on the model's TRANSFORMED feature space (after
the pipeline's preprocessing), and feature names are recovered from the
fitted ColumnTransformer so the plots are human-readable.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from scripts.data_prep import load_training, build_X_y
from scripts.models import make_model_factory

_TREE_MODELS = {"RandomForest", "ExtraTrees", "XGBoost", "LightGBM", "CatBoost"}


def _feature_names(pipeline):
    """Recover output feature names from the fitted 'prep' ColumnTransformer."""
    prep = pipeline.named_steps["prep"]
    try:
        return list(prep.get_feature_names_out())
    except Exception:
        return None


def run_shap(run_dir, target, best_algo, *, config="FULL", seed=42,
             max_background=200, pipeline=None):
    """
    Fit best_algo on the full training data for `target`, compute SHAP
    values, and write the importance CSV + two plots into run_dir/figures/.
    Returns the ranked importance DataFrame.
    pipeline: an already fitted pipeline to explain (revised runs: CatBoost tuned on the
    full training set). If None, best_algo is built with library defaults (first version).
    """
    run_dir = Path(run_dir)
    fig_dir = run_dir / "figures"; fig_dir.mkdir(exist_ok=True)

    df = load_training(target, verify=False)
    X, y, nums, cats = build_X_y(df, target, config)
    if pipeline is None:
        pipeline = make_model_factory(best_algo, random_state=seed)(nums, cats)
        pipeline.fit(X, y)

    prep = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]
    Xt = prep.transform(X)
    if hasattr(Xt, "toarray"):
        Xt = Xt.toarray()
    names = _feature_names(pipeline) or [f"f{i}" for i in range(Xt.shape[1])]

    # choose explainer
    if best_algo in _TREE_MODELS:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(Xt)
        explainer_kind = "TreeExplainer(exact)"
    else:
        bg = shap.utils.sample(Xt, min(max_background, Xt.shape[0]), random_state=seed)
        explainer = shap.KernelExplainer(model.predict, bg)
        sv = explainer.shap_values(Xt, nsamples=100)
        explainer_kind = "KernelExplainer(approx)"
    sv = np.asarray(sv)

    mean_abs = np.abs(sv).mean(axis=0)
    imp = (pd.DataFrame({"feature": names, "mean_abs_shap": mean_abs})
           .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
    imp["target"] = target; imp["model"] = best_algo; imp["explainer"] = explainer_kind
    imp.to_csv(run_dir / f"feature_importance_{target}.csv", index=False)

    # bar plot (ranked mean |SHAP|)
    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top.feature, top.mean_abs_shap, color="#1f4e78", alpha=0.85)
    ax.set_xlabel("mean |SHAP value|  (impact on predicted strength)")
    ax.set_title(f"{target} — feature importance ({best_algo}, {explainer_kind})")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.15)
    fig.tight_layout(); fig.savefig(fig_dir / f"shap_bar_{target}.png", dpi=200,
                                    bbox_inches="tight"); plt.close(fig)

    # beeswarm (distribution of effects)
    try:
        plt.figure()
        shap.summary_plot(sv, features=Xt, feature_names=names, show=False,
                          max_display=15, plot_size=(7, 5))
        plt.title(f"{target} — SHAP summary ({best_algo})", fontsize=10)
        plt.tight_layout()
        plt.savefig(fig_dir / f"shap_beeswarm_{target}.png", dpi=200,
                    bbox_inches="tight")
        plt.close()
    except Exception as e:
        print(f"[shap] beeswarm skipped for {target}: {e}")

    return imp


if __name__ == "__main__":
    import sys, json
    run_dir = Path(sys.argv[1])
    chosen = json.loads((run_dir / "conformal_models.json").read_text())
    for tgt, algo in chosen.items():
        print(f"[shap] {tgt}: explaining {algo}")
        imp = run_shap(run_dir, tgt, algo)
        print(imp.head(8).to_string(index=False))
        print()
