"""
run.py
------
End-to-end demo run of the RPC-ML pipeline (Paper 1: CS/ML track).
Runs on DEMO data (data/raw/demo_rpc_data.csv) so the pipeline can be
verified before real lab data arrives.

Usage:
    python scripts/make_demo_data.py   # only needed once, to create demo data
    python run.py
"""

from pathlib import Path
from scripts.data_prep import (
    load_raw_data, basic_clean, report_counts_per_test_type, get_features_target_groups
)
from scripts.models import get_algorithms
from scripts.evaluate import benchmark_algorithms
from scripts.generate_report import generate_report

DATA_PATH = Path("data/raw/demo_rpc_data.csv")
TEST_TYPES = ["CC", "ST", "FB"]  # per your instruction: we need all three


def main():
    print("=" * 60)
    print("RPC-ML-2026 pipeline run")
    print("=" * 60)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run `python scripts/make_demo_data.py` first."
        )

    df = load_raw_data(DATA_PATH)
    print(f"\nLoaded {len(df)} specimen rows, {df['mix_id'].nunique()} unique mixes.")

    report_counts_per_test_type(df)
    df = basic_clean(df)

    all_results = {}
    for test_type in TEST_TYPES:
        print("\n" + "-" * 60)
        print(f"Benchmarking algorithms for test_type = {test_type}")
        print("-" * 60)

        X, y, groups = get_features_target_groups(df, test_type)
        n_rows = len(X)
        n_groups = groups.nunique()
        print(f"  {n_rows} rows across {n_groups} mixes")

        if n_rows < 20:
            print(f"  Too few rows to benchmark meaningfully -- skipping {test_type}.")
            continue

        algorithms = get_algorithms()
        results_df = benchmark_algorithms(X, y, groups, algorithms, n_splits=5)
        all_results[test_type] = results_df

        print(results_df.to_string(index=False))

        out_path = Path("figures") / f"benchmark_results_{test_type}.csv"
        out_path.parent.mkdir(exist_ok=True)
        results_df.to_csv(out_path, index=False)
        print(f"  Saved results -> {out_path}")

    print("\n" + "=" * 60)
    print("Pipeline run complete.")
    print("=" * 60)
    for test_type, results_df in all_results.items():
        best = results_df.iloc[0]
        print(f"  Best for {test_type}: {best['algorithm']} "
              f"(RMSE={best['RMSE_mean']:.2f}, R2={best['R2_mean']:.2f})")

    report_path = generate_report(df, all_results, data_path=str(DATA_PATH))
    print(f"\nExcel report generated -> {report_path}")


if __name__ == "__main__":
    main()
