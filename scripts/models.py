"""
models.py
---------
Defines the algorithm benchmark from the Concept Note:
  Ridge, SVR, RandomForest, XGBoost, LightGBM, CatBoost, MLP

Each algorithm is only added to the benchmark if its package is
installed -- so this script runs everywhere, but gives you the FULL
6-8 algorithm benchmark on your machine (you have all of them installed).
"""

from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor


def get_algorithms(random_state: int = 42) -> dict:
    algos = {
        "Ridge": Ridge(alpha=1.0),
        "SVR": SVR(kernel="rbf", C=10, epsilon=0.5),
        "RandomForest": RandomForestRegressor(n_estimators=300, random_state=random_state),
        "MLP": MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=2000, random_state=random_state),
    }

    try:
        from xgboost import XGBRegressor
        algos["XGBoost"] = XGBRegressor(
            n_estimators=300, max_depth=5, learning_rate=0.05, random_state=random_state
        )
    except ImportError:
        print("  [models.py] xgboost not installed -- skipping XGBoost")

    try:
        from lightgbm import LGBMRegressor
        algos["LightGBM"] = LGBMRegressor(
            n_estimators=300, max_depth=5, learning_rate=0.05, random_state=random_state, verbosity=-1
        )
    except ImportError:
        print("  [models.py] lightgbm not installed -- skipping LightGBM")

    try:
        from catboost import CatBoostRegressor
        algos["CatBoost"] = CatBoostRegressor(
            iterations=300, depth=5, learning_rate=0.05, random_state=random_state, verbose=False
        )
    except ImportError:
        print("  [models.py] catboost not installed -- skipping CatBoost")

    return algos
