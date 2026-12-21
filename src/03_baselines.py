"""Step 2b: Benchmark Baselines (Naive Persistence & Per-Route Log-Return Multi-Output Ridge)."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".mplconfig"),
)

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "clean_tft_dataset.parquet"
METRICS_OUT_PATH = ROOT_DIR / "outputs" / "baseline_metrics.csv"

MAX_ENCODER_LENGTH = 14
MAX_PREDICTION_LENGTH = 7

TARGET_COL = "Freight_Rate"
KNOWN_FUTURE_REAL_COLS = ["DayOfWeek", "Month", "DayOfMonth"]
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


def build_route_windows(df: pd.DataFrame) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Build rolling (encoder=14, horizon=7) windows per route and target split.

    Targets:
      - y: raw Freight_Rate levels at t+1..t+7
      - y_log_ret: cumulative log-returns log(Freight_Rate_{t+h} / Freight_Rate_t) for h=1..7
    Features:
      - 14-day encoder history of daily target log-returns + past-observed reals
      - 7-day known future calendar features (DayOfWeek, Month, DayOfMonth)
    """
    route_windows: dict[str, dict[str, dict[str, np.ndarray]]] = {}

    for route in sorted(df["Route"].unique()):
        g = df[df["Route"] == route].sort_values("time_idx").reset_index(drop=True)
        target_vals = g[TARGET_COL].to_numpy(dtype=np.float64)
        log_target = np.log(target_vals)
        daily_log_ret = np.zeros_like(log_target)
        daily_log_ret[1:] = log_target[1:] - log_target[:-1]

        past_vals = g[PAST_OBSERVED_REAL_COLS].to_numpy(dtype=np.float64)
        hist_vals = np.column_stack([daily_log_ret, past_vals])
        cal_vals = g[KNOWN_FUTURE_REAL_COLS].to_numpy(dtype=np.float64)
        splits = g["Temporal_Split"].to_numpy()

        buckets: dict[str, dict[str, list]] = {
            split: {"X": [], "y": [], "y_log_ret": [], "y_origin": []}
            for split in ("train", "validation", "test")
        }

        n = len(g)
        # Forecast horizon starts at i (t+1) and ends at i + 6 (t+7)
        # Encoder covers [i - 14, ..., i - 1], with origin t = i - 1
        for i in range(MAX_ENCODER_LENGTH, n - MAX_PREDICTION_LENGTH + 1):
            horizon_splits = splits[i : i + MAX_PREDICTION_LENGTH]
            if not np.all(horizon_splits == horizon_splits[0]):
                continue
            split = str(horizon_splits[0])
            if split not in buckets:
                continue

            enc_flat = hist_vals[i - MAX_ENCODER_LENGTH : i].ravel()
            fut_cal_flat = cal_vals[i : i + MAX_PREDICTION_LENGTH].ravel()
            x_row = np.concatenate([enc_flat, fut_cal_flat])

            y_row = target_vals[i : i + MAX_PREDICTION_LENGTH]
            y_origin = target_vals[i - 1]
            y_log_ret_row = np.log(y_row / y_origin)

            buckets[split]["X"].append(x_row)
            buckets[split]["y"].append(y_row)
            buckets[split]["y_log_ret"].append(y_log_ret_row)
            buckets[split]["y_origin"].append(y_origin)

        route_windows[route] = {}
        for split, b in buckets.items():
            route_windows[route][split] = {
                "X": np.asarray(b["X"], dtype=np.float64),
                "y": np.asarray(b["y"], dtype=np.float64),
                "y_log_ret": np.asarray(b["y_log_ret"], dtype=np.float64),
                "y_origin": np.asarray(b["y_origin"], dtype=np.float64),
            }

    return route_windows


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_origin: np.ndarray
) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), and Directional Accuracy (%)."""
    errors = y_pred - y_true
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mape = float(np.mean(np.abs(errors) / np.maximum(np.abs(y_true), 1e-8)) * 100.0)

    # Compare predicted move sign vs actual move sign relative to origin y_t
    true_dir = np.sign(y_true - y_origin[:, None])
    pred_dir = np.sign(y_pred - y_origin[:, None])
    dir_acc = float(np.mean(true_dir == pred_dir) * 100.0)

    return {
        "n_windows": int(y_true.shape[0]),
        "MAE": mae,
        "RMSE": rmse,
        "MAPE_pct": mape,
        "DirAcc_pct": dir_acc,
    }


def main() -> None:
    print(f"Loading cleaned dataset: {DATA_PATH}")
    df = pd.read_parquet(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])

    route_windows = build_route_windows(df)
    routes = sorted(route_windows.keys())
    print(
        f"Window configuration: encoder={MAX_ENCODER_LENGTH}, horizon={MAX_PREDICTION_LENGTH}"
    )
    for split in ("train", "validation", "test"):
        route_counts = {r: int(len(route_windows[r][split]["y"])) for r in routes}
        total = sum(route_counts.values())
        print(f"  - {split:<10s}: {total:3d} windows {route_counts}")

    # Train one Multi-Output Ridge model per Route on cumulative log-returns strictly using train windows
    ridge_models = {}
    for route in routes:
        X_train = route_windows[route]["train"]["X"]
        y_lr_train = route_windows[route]["train"]["y_log_ret"]
        model = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
        model.fit(X_train, y_lr_train)
        ridge_models[route] = model
        print(
            f"Trained per-route Ridge (log-return, alpha=100.0) for {route}: "
            f"{X_train.shape[0]} train windows x {X_train.shape[1]} features."
        )

    results = []
    for split_name in ("validation", "test"):
        all_y_true = []
        all_y_origin = []
        all_pred_naive = []
        all_pred_ridge = []

        per_route_rows_naive = []
        per_route_rows_ridge = []

        for route in routes:
            data = route_windows[route][split_name]
            y_true = data["y"]
            y_origin = data["y_origin"]

            # a) Naive Persistence Baseline: y_hat_{t+h} = y_t
            y_pred_naive = np.repeat(y_origin[:, None], MAX_PREDICTION_LENGTH, axis=1)

            # b) Per-Route Log-Return Multi-Output Ridge Regression Baseline
            pred_log_ret = ridge_models[route].predict(data["X"])
            y_pred_ridge = y_origin[:, None] * np.exp(pred_log_ret)

            per_route_rows_naive.append(
                {
                    "model": "Naive_Persistence",
                    "split": split_name,
                    "route": route,
                    **compute_metrics(y_true, y_pred_naive, y_origin),
                }
            )
            per_route_rows_ridge.append(
                {
                    "model": "Ridge_Regression",
                    "split": split_name,
                    "route": route,
                    **compute_metrics(y_true, y_pred_ridge, y_origin),
                }
            )

            all_y_true.append(y_true)
            all_y_origin.append(y_origin)
            all_pred_naive.append(y_pred_naive)
            all_pred_ridge.append(y_pred_ridge)

        y_true_all = np.vstack(all_y_true)
        y_origin_all = np.concatenate(all_y_origin)
        y_pred_naive_all = np.vstack(all_pred_naive)
        y_pred_ridge_all = np.vstack(all_pred_ridge)

        results.append(
            {
                "model": "Naive_Persistence",
                "split": split_name,
                "route": "ALL",
                **compute_metrics(y_true_all, y_pred_naive_all, y_origin_all),
            }
        )
        results.extend(per_route_rows_naive)
        results.append(
            {
                "model": "Ridge_Regression",
                "split": split_name,
                "route": "ALL",
                **compute_metrics(y_true_all, y_pred_ridge_all, y_origin_all),
            }
        )
        results.extend(per_route_rows_ridge)

    metrics_df = pd.DataFrame(results)
    for col in ("MAE", "RMSE", "MAPE_pct", "DirAcc_pct"):
        metrics_df[col] = metrics_df[col].round(2)

    print("\n" + "=" * 84)
    print("UPDATED BASELINE FORECASTING METRICS (encoder=14, horizon=7, Ridge=log-return)")
    print("=" * 84)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    print(metrics_df.to_string(index=False))

    print(
        "\nNote: Directional Accuracy compares sign(y_pred_{t+h} - y_t) == sign(y_true_{t+h} - y_t); "
        "Naive Persistence predicts 0 change, so it only matches on exactly flat days."
    )

    METRICS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(METRICS_OUT_PATH, index=False)
    print(f"\nOverwrote baseline metrics at: {METRICS_OUT_PATH}")


if __name__ == "__main__":
    main()
