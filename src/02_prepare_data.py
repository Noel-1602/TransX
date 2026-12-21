"""Step 2a: Causal Data Preparation for TransX TFT forecasting pipeline."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".mplconfig"),
)

from pathlib import Path
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = ROOT_DIR / "data" / "freight_dataset.csv"
OUTPUT_PATH = ROOT_DIR / "data" / "clean_tft_dataset.parquet"

ID_AND_TARGET_COLS = [
    "Date",
    "time_idx",
    "Route",
    "Temporal_Split",
    "Freight_Rate",
]

STATIC_CATEGORICAL_COLS = [
    "Vessel_Type",
    "Cargo_Type",
    "Loading_Port",
    "Destination_Port",
]

KNOWN_FUTURE_REAL_COLS = [
    "DayOfWeek",
    "Month",
    "DayOfMonth",
]

PAST_OBSERVED_REAL_COLS = [
    "Bid_Ask_Spread",
    "BDI",
    "VLSFO_Singapore",
    "Iron_Ore_62Fe_USD_dmt",
    "Newcastle_Coal_Price_USD",
    "Port_Waiting_Days_Mean",
    "Anchorage_Queue_Total_Vessels",
    "Fleet_Utilization_Mu",
    "Wind_Speed_Mean",
    "Wave_Height_Mean_m",
]

KEEP_COLS = (
    ID_AND_TARGET_COLS
    + STATIC_CATEGORICAL_COLS
    + KNOWN_FUTURE_REAL_COLS
    + PAST_OBSERVED_REAL_COLS
)


def main() -> None:
    print(f"Loading raw dataset: {RAW_DATA_PATH}")
    df = pd.read_csv(RAW_DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])

    # Strict chronological ordering per Route
    df = df.sort_values(["Route", "Date"]).reset_index(drop=True)

    # Continuous integer time_idx (0, 1, ..., N-1) per Route
    df["time_idx"] = df.groupby("Route").cumcount().astype("int64")

    # Select clean, high-signal column set (automatically drops Voyage_Distance_nm,
    # *_lag1_obs, *_lag5_obs, *_prev5_*, *_prev20_*, and missing-flag columns)
    missing_expected = [c for c in KEEP_COLS if c not in df.columns]
    if missing_expected:
        raise ValueError(f"Expected columns missing from raw dataset: {missing_expected}")

    dropped_cols = [c for c in df.columns if c not in KEEP_COLS]
    df = df[KEEP_COLS].copy()

    # Track nulls before imputation
    nulls_before = df.isna().sum()
    nulls_before = nulls_before[nulls_before > 0]
    print(f"\nDropped {len(dropped_cols)} columns (null distance, precomputed lags/rolling, flags, extras).")
    print(f"Kept {len(df.columns)} columns: {list(df.columns)}")
    print("\nNull counts before causal imputation:")
    if nulls_before.empty:
        print("  None")
    else:
        for col, cnt in nulls_before.items():
            print(f"  - {col}: {cnt}")

    # Step 1: Causal forward-fill within each Route (never uses future values)
    impute_cols = KNOWN_FUTURE_REAL_COLS + PAST_OBSERVED_REAL_COLS + ["Freight_Rate"]
    df[impute_cols] = df.groupby("Route")[impute_cols].ffill()

    # Step 2: Fill any remaining leading NaNs using medians computed strictly from train split per Route
    remaining_before_median = df[impute_cols].isna().sum()
    leading_cols = remaining_before_median[remaining_before_median > 0]
    if not leading_cols.empty:
        print("\nLeading NaNs after ffill (filling with train-split per-route medians):")
        train_medians = (
            df[df["Temporal_Split"] == "train"]
            .groupby("Route")[impute_cols]
            .median()
        )
        for col in leading_cols.index:
            cnt = int(leading_cols[col])
            print(f"  - {col}: {cnt}")
            for route in df["Route"].unique():
                mask = (df["Route"] == route) & (df[col].isna())
                if mask.any():
                    df.loc[mask, col] = train_medians.loc[route, col]
    else:
        print("\nNo leading NaNs remained after causal ffill.")

    # Ensure categoricals are strings
    for col in ["Route", "Temporal_Split"] + STATIC_CATEGORICAL_COLS:
        df[col] = df[col].astype(str)

    # Assert zero nulls across entire cleaned dataframe
    total_nulls = int(df.isna().sum().sum())
    assert total_nulls == 0, f"Expected 0 nulls after imputation, found {total_nulls}"

    # Verify continuous time_idx per route
    print("\nRoute & time_idx verification:")
    for route, grp in df.groupby("Route"):
        min_idx, max_idx = int(grp["time_idx"].min()), int(grp["time_idx"].max())
        expected = len(grp) - 1
        assert min_idx == 0 and max_idx == expected, (
            f"Non-continuous time_idx for {route}: {min_idx}..{max_idx} (expected 0..{expected})"
        )
        print(
            f"  - {route}: {len(grp)} rows | time_idx {min_idx}..{max_idx} | "
            f"{grp['Date'].min().strftime('%Y-%m-%d')} to {grp['Date'].max().strftime('%Y-%m-%d')}"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT_PATH, index=False)
    print(f"\nASSERT PASSED: 0 nulls across {df.shape[0]} rows x {df.shape[1]} columns.")
    print(f"Saved cleaned dataset to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
