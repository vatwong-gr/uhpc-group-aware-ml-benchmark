"""
evaluate.py
-----------
Leakage-safe evaluation using GroupKFold, where the GROUP is mix_id.

WHY GroupKFold and not plain KFold:
Multiple specimen rows can share the same mix_id (e.g. one mix tested for
CC, ST, and FB -- or replicate specimens). Plain random KFold could put
some rows from a mix in the TRAIN fold and others from the SAME mix in the
TEST fold. The model could then partly "recognize" that mix and look more
accurate than it really is on genuinely new recipes. GroupKFold guarantees
every row from a given mix_id stays entirely in one fold.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def benchmark_algorithms(X, y, groups, algorithms: dict, n_splits: int = 5, random_state: int = 42):
    """
    Runs GroupKFold cross-validation for every algorithm in `algorithms`.
    Returns a results DataFrame with mean +/- std for MAE, RMSE, R2.
    """
    n_splits = min(n_splits, groups.nunique())  # can't have more folds than groups
    gkf = GroupKFold(n_splits=n_splits)

    results = []
    for name, model in algorithms.items():
        maes, rmses, r2s = [], [], []
        for train_idx, test_idx in gkf.split(X, y, groups):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            maes.append(mean_absolute_error(y_test, preds))
            rmses.append(np.sqrt(mean_squared_error(y_test, preds)))
            r2s.append(r2_score(y_test, preds))

        results.append({
            "algorithm": name,
            "MAE_mean": np.mean(maes), "MAE_std": np.std(maes),
            "RMSE_mean": np.mean(rmses), "RMSE_std": np.std(rmses),
            "R2_mean": np.mean(r2s), "R2_std": np.std(r2s),
        })

    results_df = pd.DataFrame(results).sort_values("RMSE_mean")
    return results_df
