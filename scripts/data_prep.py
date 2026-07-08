"""
data_prep.py
------------
Loading + cleaning + feature/target splitting, following the golden rules
in RPC_ML_Dataset_Spec.pdf:
  - one row = one specimen (never average replicates away)
  - mix_id is the GROUP KEY (used later for leakage-safe cross-validation)
  - long format: test_type (CC/ST/FB) + strength_MPa
"""

import pandas as pd
from pathlib import Path

# Columns we feed the model as INPUT FEATURES.
# We deliberately EXCLUDE identifiers (mix_id, specimen_id, source) and
# anything that leaks the answer (specimen_geometry/standard are just
# metadata about the test, not the mix).
FEATURE_COLUMNS = [
    "cement_kg", "silica_fume_kg", "fly_ash_kg", "ggbfs_kg", "quartz_powder_kg",
    "fine_sand_kg", "coarse_agg_kg", "water_kg", "superplast_kg", "steel_fiber_kg",
    "w_b", "fa_repl_pct", "sf_b", "ggbfs_pct", "s_ca", "steel_fiber_vol_pct",
    "fiber_L_mm", "fiber_d_mm", "curing_temp_C", "age_days",
    # categorical columns -- need encoding before modeling, handled below
    "fiber_type", "curing_type",
]

TARGET_COLUMN = "strength_MPa"
GROUP_COLUMN = "mix_id"
TEST_TYPE_COLUMN = "test_type"


def load_raw_data(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def report_counts_per_test_type(df: pd.DataFrame) -> pd.Series:
    """
    Spec instruction: 'Count rows per test_type before modeling.'
    Conformal UQ wants ~80-100+ rows per property to calibrate properly.
    """
    counts = df[TEST_TYPE_COLUMN].value_counts()
    print("Rows per test_type:")
    print(counts)
    for tt, n in counts.items():
        flag = "OK" if n >= 80 else "LOW -- treat as secondary/demonstration only"
        print(f"  {tt}: {n} rows -> {flag}")
    return counts


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Minimal cleaning for the demo pipeline:
      - drop rows missing the target
      - drop exact duplicate specimen rows
      - fill s_ca NaN (mixes with no coarse aggregate) with 0,
        since 0 coarse aggregate is a real, meaningful value here
    Real data will likely need more (unit fixes, outlier checks, etc.) --
    this is intentionally the simplest version to get run.py working end to end.
    """
    df = df.copy()
    before = len(df)
    df = df.dropna(subset=[TARGET_COLUMN])
    df = df.drop_duplicates(subset=["specimen_id"])
    df["s_ca"] = df["s_ca"].fillna(0)
    after = len(df)
    if before != after:
        print(f"basic_clean: dropped {before - after} rows (missing target / duplicates)")
    return df


def get_features_target_groups(df: pd.DataFrame, test_type: str):
    """
    Filter to ONE test_type (model per property, per the spec), then
    split into X (features), y (target), groups (mix_id, for GroupKFold).
    """
    subset = df[df[TEST_TYPE_COLUMN] == test_type].copy()

    # one-hot encode the two categorical columns
    subset = pd.get_dummies(subset, columns=["fiber_type", "curing_type"], drop_first=True)

    feature_cols = [c for c in subset.columns if c in FEATURE_COLUMNS or
                     c.startswith("fiber_type_") or c.startswith("curing_type_")]

    X = subset[feature_cols]
    y = subset[TARGET_COLUMN]
    groups = subset[GROUP_COLUMN]
    return X, y, groups
