"""Grid-edge rule for SVR and MLP (R2 protocol c1).

If the chosen value of a parameter sits on the lowest or highest value of its
grid in at least 3 of the 5 outer folds, in any target x split x size cell,
that grid is extended once by one step beyond the edge and the algorithm is
rerun in every cell. Only ordered numeric parameters take part; gamma "scale",
hidden_layer_sizes and learning_rate_init are outside the rule.
"""

import ast
import copy

import pandas as pd

# parameter -> step beyond the edge (multiply above the top, divide below the bottom)
RULE = {
    "SVR": {"model__regressor__C": 10, "model__regressor__epsilon": 2,
            "model__regressor__gamma": 10},
    "MLP": {"model__regressor__alpha": 10},
}
MIN_FOLDS = 3
CELL = ["target", "split_mode", "size_config", "algorithm"]


def _numeric(values):
    return sorted(v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool))


def edge_counts(per_fold: pd.DataFrame, grids: dict) -> pd.DataFrame:
    """Per cell and parameter: folds that chose the lowest / highest grid value."""
    done = per_fold[(per_fold["status"] == "OK") & per_fold["algorithm"].isin(RULE)]
    rows = []
    for key, cell in done.groupby(CELL):
        algo = key[-1]
        chosen = [ast.literal_eval(bp) for bp in cell["best_params"]]
        for param in RULE[algo]:
            values = _numeric(grids[algo][param])
            low, high = values[0], values[-1]
            picks = [c[param] for c in chosen]
            rows.append({**dict(zip(CELL, key)), "param": param,
                         "grid_low": low, "grid_high": high, "n_folds": len(picks),
                         "folds_at_low": sum(p == low for p in picks),
                         "folds_at_high": sum(p == high for p in picks)})
    return pd.DataFrame(rows)


def extend_grids(counts: pd.DataFrame, grids: dict):
    """Grids extended once where the rule fires; returns (new_grids, extensions)."""
    new = copy.deepcopy(grids)
    extensions = []
    for (algo, param), sub in counts.groupby(["algorithm", "param"]):
        step = RULE[algo][param]
        # plain floats, so best_params stays parseable text after the rerun
        low, high = float(sub["grid_low"].iloc[0]), float(sub["grid_high"].iloc[0])
        for side, at_edge, value in (("low", sub["folds_at_low"], round(low / step, 12)),
                                     ("high", sub["folds_at_high"], round(high * step, 12))):
            if (at_edge >= MIN_FOLDS).any():
                new[algo][param] = sorted(new[algo][param] + [value], key=_order)
                extensions.append({"algorithm": algo, "param": param, "side": side,
                                   "edge": low if side == "low" else high, "added": value})
    return new, extensions


def _order(v):
    # keep "scale" first, numbers ascending
    return (0, 0) if isinstance(v, str) else (1, v)
