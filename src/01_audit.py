"""Step 1: Dataset Audit for TransX freight_dataset.csv."""

from pathlib import Path
import pandas as pd


DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "freight_dataset.csv"


def main() -> None:
    print(f"Loading dataset: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])

    print("\n" + "=" * 72)
    print("a) DATASET SHAPE & COLUMN NAMES")
    print("=" * 72)
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Columns ({len(df.columns)}):")
    for idx, col in enumerate(df.columns, start=1):
        print(f"  {idx:2d}. {col}")

    print("\n" + "=" * 72)
    print("b) SUMMARY BY ROUTE AND TEMPORAL_SPLIT")
    print("=" * 72)
    grouped = (
        df.groupby(["Route", "Temporal_Split"], sort=True)
        .agg(
            row_count=("Freight_Rate", "size"),
            min_date=("Date", "min"),
            max_date=("Date", "max"),
            rate_min=("Freight_Rate", "min"),
            rate_mean=("Freight_Rate", "mean"),
            rate_max=("Freight_Rate", "max"),
        )
        .reset_index()
    )
    grouped["min_date"] = grouped["min_date"].dt.strftime("%Y-%m-%d")
    grouped["max_date"] = grouped["max_date"].dt.strftime("%Y-%m-%d")
    grouped["rate_mean"] = grouped["rate_mean"].round(2)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    print(grouped.to_string(index=False))

    print("\n" + "=" * 72)
    print("c) COLUMNS WITH MISSING VALUES (EXACT NULL COUNTS)")
    print("=" * 72)
    null_counts = df.isna().sum()
    null_cols = null_counts[null_counts > 0].sort_values(ascending=False)
    if null_cols.empty:
        print("No columns contain missing values.")
    else:
        print(f"{len(null_cols)} columns contain missing values (out of {len(df.columns)} total):")
        for col, cnt in null_cols.items():
            pct = (cnt / len(df)) * 100
            print(f"  - {col:<45s} {cnt:4d} / {len(df)} ({pct:6.2f}%)")

    print("\n" + "=" * 72)
    print("d) VOYAGE_DISTANCE_NM NULL CHECK")
    print("=" * 72)
    if "Voyage_Distance_nm" in df.columns:
        vd_nulls = int(df["Voyage_Distance_nm"].isna().sum())
        total_rows = len(df)
        is_all_null = vd_nulls == total_rows
        print(f"Voyage_Distance_nm null count: {vd_nulls} / {total_rows} ({(vd_nulls / total_rows) * 100:.2f}%)")
        if is_all_null:
            print("CONFIRMED: Voyage_Distance_nm is 100% null and safe to drop.")
        else:
            print("WARNING: Voyage_Distance_nm is NOT 100% null; inspect before dropping.")
    else:
        print("WARNING: Column 'Voyage_Distance_nm' not found in dataset.")


if __name__ == "__main__":
    main()
