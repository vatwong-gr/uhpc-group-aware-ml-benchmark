"""
make_demo_data.py
------------------
Generates a FAKE (but structurally realistic) dataset that follows the
RPC-ML Dataset Specification exactly (same columns, same long-format layout).

WHY THIS EXISTS:
We don't have real lab data yet. This lets us build and test the entire
pipeline (cleaning -> modeling -> SHAP -> conformal intervals) TODAY, so
that when real data arrives, we just replace the CSV this script produces
and everything downstream keeps working unchanged.

Run this once to create data/raw/demo_rpc_data.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)  # fixed seed = reproducible fake data

N_MIXES = 120  # ~120 mixes, similar order of magnitude to the real ~300 planned


def generate_mix_level_data(n_mixes: int) -> pd.DataFrame:
    """Generate one row per MIX (recipe) with ingredient columns."""
    mix_id = [f"M{i:03d}" for i in range(1, n_mixes + 1)]

    cement_kg = RNG.uniform(450, 850, n_mixes)
    silica_fume_kg = RNG.uniform(100, 300, n_mixes)
    fly_ash_kg = RNG.uniform(0, 500, n_mixes)
    ggbfs_kg = RNG.uniform(0, 400, n_mixes)
    quartz_powder_kg = RNG.uniform(0, 400, n_mixes)
    fine_sand_kg = RNG.uniform(800, 1200, n_mixes)
    # ~30% of mixes have coarse aggregate (the RPC-CA variant), rest = 0
    has_ca = RNG.random(n_mixes) < 0.3
    coarse_agg_kg = np.where(has_ca, RNG.uniform(200, 400, n_mixes), 0.0)
    water_kg = RNG.uniform(150, 250, n_mixes)
    superplast_kg = RNG.uniform(10, 60, n_mixes)
    steel_fiber_kg = RNG.uniform(0, 160, n_mixes)

    binder = cement_kg + silica_fume_kg + fly_ash_kg + ggbfs_kg
    w_b = water_kg / binder
    fa_repl_pct = 100 * fly_ash_kg / binder
    sf_b = silica_fume_kg / binder
    ggbfs_pct = 100 * ggbfs_kg / binder
    s_ca = np.where(coarse_agg_kg > 0, fine_sand_kg / np.maximum(coarse_agg_kg, 1), np.nan)
    steel_density = 7850  # kg/m3, used just to fake a volume %
    steel_fiber_vol_pct = 100 * steel_fiber_kg / steel_density

    fiber_type = RNG.choice(["single", "hybrid"], n_mixes, p=[0.7, 0.3])
    fiber_L_mm = RNG.uniform(10, 20, n_mixes)
    fiber_d_mm = RNG.uniform(0.15, 0.3, n_mixes)

    curing_type = RNG.choice(["water", "steam", "heat"], n_mixes, p=[0.5, 0.3, 0.2])
    curing_temp_C = np.where(curing_type == "water", 20,
                     np.where(curing_type == "steam", 60, 90)).astype(float)
    age_days = RNG.choice([7, 28, 56, 90], n_mixes, p=[0.15, 0.55, 0.2, 0.1])

    source = RNG.choice(["KUCSC", "MSU"], n_mixes, p=[0.6, 0.4])

    df = pd.DataFrame({
        "mix_id": mix_id,
        "source": source,
        "cement_kg": cement_kg,
        "silica_fume_kg": silica_fume_kg,
        "fly_ash_kg": fly_ash_kg,
        "ggbfs_kg": ggbfs_kg,
        "quartz_powder_kg": quartz_powder_kg,
        "fine_sand_kg": fine_sand_kg,
        "coarse_agg_kg": coarse_agg_kg,
        "water_kg": water_kg,
        "superplast_kg": superplast_kg,
        "steel_fiber_kg": steel_fiber_kg,
        "w_b": w_b,
        "fa_repl_pct": fa_repl_pct,
        "sf_b": sf_b,
        "ggbfs_pct": ggbfs_pct,
        "s_ca": s_ca,
        "steel_fiber_vol_pct": steel_fiber_vol_pct,
        "fiber_type": fiber_type,
        "fiber_L_mm": fiber_L_mm,
        "fiber_d_mm": fiber_d_mm,
        "curing_type": curing_type,
        "curing_temp_C": curing_temp_C,
        "age_days": age_days,
    })
    return df


def fake_strength(row, test_type):
    """
    A made-up (not physically rigorous) formula so the fake strengths
    respond sensibly to inputs -- e.g. lower w/b => higher strength,
    more age => higher strength, fibers help tensile/flexural more than
    compressive. This is ONLY so the demo dataset isn't pure noise; it
    has no scientific meaning.
    """
    base = 220 - 250 * row["w_b"] + 0.05 * row["sf_b"] * 100
    base += 3 * np.log1p(row["age_days"])
    base -= 0.02 * row["fa_repl_pct"]  # mild strength penalty from FA at high replacement
    base += 5 * row["steel_fiber_vol_pct"]
    noise = RNG.normal(0, 6)

    if test_type == "CC":
        val = base + noise
        return float(np.clip(val, 60, 170))
    elif test_type == "ST":
        val = 0.09 * base + 2 * row["steel_fiber_vol_pct"] + noise * 0.3
        return float(np.clip(val, 4, 18))
    elif test_type == "FB":
        val = 0.16 * base + 3 * row["steel_fiber_vol_pct"] + noise * 0.5
        return float(np.clip(val, 8, 35))


SPECIMEN_INFO = {
    "CC": {"geometry": "cube 100 mm", "standard": "ASTM C39"},
    "ST": {"geometry": "cyl Ø100x200 mm", "standard": "ASTM C496"},
    "FB": {"geometry": "prism 100x100x400 mm", "standard": "ASTM C1609/C78"},
}


def expand_to_long_format(mix_df: pd.DataFrame) -> pd.DataFrame:
    """
    Turn one-row-per-mix into one-row-per-specimen (long format),
    exactly like the dataset spec's mock sample. Every mix gets a
    CC row (compressive is always tested). ~75% also get ST, ~75% also
    get FB (simulating real-world sparsity, per the spec's warning).
    """
    rows = []
    for _, row in mix_df.iterrows():
        test_types = ["CC"]
        if RNG.random() < 0.75:
            test_types.append("ST")
        if RNG.random() < 0.75:
            test_types.append("FB")

        for tt in test_types:
            specimen_row = row.to_dict()
            specimen_row["test_type"] = tt
            specimen_row["specimen_id"] = f"{row['mix_id']}_{tt}_S01"
            specimen_row["specimen_geometry"] = SPECIMEN_INFO[tt]["geometry"]
            specimen_row["standard"] = SPECIMEN_INFO[tt]["standard"]
            specimen_row["strength_MPa"] = round(fake_strength(row, tt), 1)
            rows.append(specimen_row)

    long_df = pd.DataFrame(rows)

    # reorder columns to match the spec: identifiers, ingredients, ratios, test/target
    col_order = [
        "mix_id", "specimen_id", "source",
        "cement_kg", "silica_fume_kg", "fly_ash_kg", "ggbfs_kg", "quartz_powder_kg",
        "fine_sand_kg", "coarse_agg_kg", "water_kg", "superplast_kg", "steel_fiber_kg",
        "w_b", "fa_repl_pct", "sf_b", "ggbfs_pct", "s_ca", "steel_fiber_vol_pct",
        "fiber_type", "fiber_L_mm", "fiber_d_mm",
        "curing_type", "curing_temp_C", "age_days",
        "test_type", "specimen_geometry", "standard", "strength_MPa",
    ]
    return long_df[col_order]


if __name__ == "__main__":
    mix_df = generate_mix_level_data(N_MIXES)
    long_df = expand_to_long_format(mix_df)

    out_path = Path(__file__).resolve().parents[1] / "data" / "raw" / "demo_rpc_data.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    long_df.to_csv(out_path, index=False)

    print(f"Wrote {len(long_df)} specimen rows from {N_MIXES} mixes -> {out_path}")
    print("\nRows per test_type:")
    print(long_df["test_type"].value_counts())
