"""Step 4: Final Untouched Test Evaluation, Explainability & Visualizations."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MPLCONFIGDIR"] = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".mplconfig"
)

from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet

warnings.filterwarnings("ignore", category=UserWarning)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "clean_tft_dataset.parquet"
ARTIFACTS_PATH = ROOT_DIR / "outputs" / "tft_artifacts.pt"
BASELINE_METRICS_PATH = ROOT_DIR / "outputs" / "baseline_metrics.csv"

OUT_DIR = ROOT_DIR / "outputs"
TABLE_A_PATH = OUT_DIR / "final_test_metrics.csv"
TABLE_B_PATH = OUT_DIR / "test_metrics_by_horizon.csv"
PREDICTIONS_PATH = OUT_DIR / "tft_test_predictions.csv"
IMPORTANCE_PATH = OUT_DIR / "tft_feature_importance.csv"

PLOT_FORECAST_PATH = OUT_DIR / "test_forecast_actual_vs_pred.png"
PLOT_IMPORTANCE_PATH = OUT_DIR / "tft_variable_importance.png"
PLOT_HORIZON_PATH = OUT_DIR / "horizon_error_profile.png"

# Baseline feature columns (mirrors src/03_baselines.py for exact R2 computation)
BASE_KNOWN_FUTURE_REAL_COLS = ["DayOfWeek", "Month", "DayOfMonth"]
BASE_PAST_OBSERVED_REAL_COLS = [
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


def prepare_features(
    df: pd.DataFrame,
    static_categoricals: list[str],
    time_varying_known_reals: list[str],
    time_varying_unknown_reals: list[str],
) -> pd.DataFrame:
    """Apply the exact same feature transformations as src/04_train_tft.py."""
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Route", "time_idx"]).reset_index(drop=True)

    dow = df["Date"].dt.dayofweek.astype(np.float64)
    doy = df["Date"].dt.dayofyear.astype(np.float64)
    df["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    df["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

    df["log_return"] = (
        df.groupby("Route")["Freight_Rate"]
        .transform(lambda s: np.log(s / s.shift(1)))
        .fillna(0.0)
    )

    for col in static_categoricals:
        df[col] = df[col].astype(str)
    df["time_idx"] = df["time_idx"].astype(int)
    for col in time_varying_known_reals[1:] + time_varying_unknown_reals:
        df[col] = df[col].astype(np.float32)

    return df


def compute_baseline_test_r2(
    raw_df: pd.DataFrame, max_encoder_length: int, max_prediction_length: int
) -> dict[tuple[str, str], float]:
    """Compute exact test R2 for Naive_Persistence and Ridge_Regression (log-return)."""
    r2_map: dict[tuple[str, str], float] = {}
    routes = sorted(raw_df["Route"].unique())

    all_true, all_naive, all_ridge = [], [], []
    for route in routes:
        g = raw_df[raw_df["Route"] == route].sort_values("time_idx").reset_index(drop=True)
        target_vals = g["Freight_Rate"].to_numpy(dtype=np.float64)
        log_target = np.log(target_vals)
        daily_lr = np.zeros_like(log_target)
        daily_lr[1:] = log_target[1:] - log_target[:-1]
        past_vals = g[BASE_PAST_OBSERVED_REAL_COLS].to_numpy(dtype=np.float64)
        hist_vals = np.column_stack([daily_lr, past_vals])
        cal_vals = g[BASE_KNOWN_FUTURE_REAL_COLS].to_numpy(dtype=np.float64)
        splits = g["Temporal_Split"].to_numpy()

        X_tr, y_lr_tr = [], []
        X_te, y_te, yo_te = [], [], []
        for i in range(max_encoder_length, len(g) - max_prediction_length + 1):
            hs = splits[i : i + max_prediction_length]
            if not np.all(hs == hs[0]):
                continue
            enc = hist_vals[i - max_encoder_length : i].ravel()
            cal = cal_vals[i : i + max_prediction_length].ravel()
            x_row = np.concatenate([enc, cal])
            y_row = target_vals[i : i + max_prediction_length]
            y_origin = target_vals[i - 1]
            if hs[0] == "train":
                X_tr.append(x_row)
                y_lr_tr.append(np.log(y_row / y_origin))
            elif hs[0] == "test":
                X_te.append(x_row)
                y_te.append(y_row)
                yo_te.append(y_origin)

        model = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
        model.fit(np.asarray(X_tr), np.asarray(y_lr_tr))

        y_te_arr = np.asarray(y_te)
        yo_te_arr = np.asarray(yo_te)
        y_naive = np.repeat(yo_te_arr[:, None], max_prediction_length, axis=1)
        y_ridge = yo_te_arr[:, None] * np.exp(model.predict(np.asarray(X_te)))

        r2_map[("Naive_Persistence", route)] = float(r2_score(y_te_arr.ravel(), y_naive.ravel()))
        r2_map[("Ridge_Regression", route)] = float(r2_score(y_te_arr.ravel(), y_ridge.ravel()))

        all_true.append(y_te_arr)
        all_naive.append(y_naive)
        all_ridge.append(y_ridge)

    y_all = np.vstack(all_true).ravel()
    r2_map[("Naive_Persistence", "ALL")] = float(r2_score(y_all, np.vstack(all_naive).ravel()))
    r2_map[("Ridge_Regression", "ALL")] = float(r2_score(y_all, np.vstack(all_ridge).ravel()))
    return r2_map


def compute_tft_metrics(
    df_sub: pd.DataFrame, n_windows: int
) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE, R2, DirAcc, PI80 Coverage, and Mean Width."""
    y_true = df_sub["actual_rate"].to_numpy(dtype=np.float64)
    y_q10 = df_sub["pred_q10"].to_numpy(dtype=np.float64)
    y_q50 = df_sub["pred_q50"].to_numpy(dtype=np.float64)
    y_q90 = df_sub["pred_q90"].to_numpy(dtype=np.float64)
    y_origin = df_sub["persistence_pred"].to_numpy(dtype=np.float64)

    errors = y_q50 - y_true
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mape = float(np.mean(np.abs(errors) / np.maximum(np.abs(y_true), 1e-8)) * 100.0)
    r2 = float(r2_score(y_true, y_q50))
    dir_acc = float(np.mean(np.sign(y_q50 - y_origin) == np.sign(y_true - y_origin)) * 100.0)
    pi80_cov = float(np.mean((y_true >= y_q10) & (y_true <= y_q90)) * 100.0)
    mean_width = float(np.mean(y_q90 - y_q10))

    return {
        "n_windows": int(n_windows),
        "MAE": mae,
        "RMSE": rmse,
        "MAPE_pct": mape,
        "R2": r2,
        "DirAcc_pct": dir_acc,
        "PI80_Coverage_pct": pi80_cov,
        "Mean_Interval_Width_USD": mean_width,
    }


def make_forecast_plot(pred_df: pd.DataFrame) -> None:
    """2-row x 2-col plot: C10_182 (top) & P3A82 (bottom) for Day 1 (t+1) and Day 7 (t+7)."""
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharey="row")
    routes = ["C10_182", "P3A82"]
    horizons = [1, 7]

    for r_idx, route in enumerate(routes):
        for c_idx, h in enumerate(horizons):
            ax = axes[r_idx, c_idx]
            sub = (
                pred_df[(pred_df["Route"] == route) & (pred_df["horizon_day"] == h)]
                .sort_values("target_date")
                .copy()
            )
            dates = pd.to_datetime(sub["target_date"])
            ax.fill_between(
                dates,
                sub["pred_q10"],
                sub["pred_q90"],
                color="#2563eb",
                alpha=0.18,
                label="TFT 80% PI (q10–q90)",
            )
            ax.plot(
                dates,
                sub["actual_rate"],
                color="#111827",
                linewidth=2.0,
                marker="o",
                markersize=4,
                label="Actual Freight Rate",
            )
            ax.plot(
                dates,
                sub["pred_q50"],
                color="#2563eb",
                linewidth=2.0,
                linestyle="-",
                marker="s",
                markersize=3.5,
                label="TFT Median (q50)",
            )
            ax.plot(
                dates,
                sub["persistence_pred"],
                color="#d97706",
                linewidth=1.4,
                linestyle="--",
                label="Naive Persistence",
            )

            ax.set_title(f"{route} — Horizon Day {h} (t+{h})", fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel("Freight Rate (USD/day)")
            if r_idx == 1:
                ax.set_xlabel("Target Date")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
            ax.tick_params(axis="x", rotation=30)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))

            if r_idx == 0 and c_idx == 0:
                ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    fig.suptitle(
        "Untouched Test Set Forecasts: Actual vs. TFT (q50 & 80% PI) vs. Naive Persistence",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(PLOT_FORECAST_PATH, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_importance_plot(imp_df: pd.DataFrame) -> None:
    """Horizontal bar charts of TFT Encoder & Static variable selection weights."""
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    groups = [
        ("encoder", "Encoder Variables (Past-Observed + Known)", "#2563eb"),
        ("static", "Static Categorical Variables", "#059669"),
    ]
    for ax, (grp, title, color) in zip(axes, groups):
        sub = (
            imp_df[imp_df["group"] == grp]
            .sort_values("importance_pct", ascending=True)
            .copy()
        )
        bars = ax.barh(sub["variable"], sub["importance_pct"], color=color, alpha=0.88)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Normalized Importance (%)")
        ax.set_xlim(0, max(sub["importance_pct"].max() * 1.22, 10))
        for bar, val in zip(bars, sub["importance_pct"]):
            ax.text(
                val + 0.4,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%",
                va="center",
                fontsize=9,
            )
        ax.grid(axis="y", visible=False)

    fig.suptitle(
        "TFT Variable Selection Importance (Test Set, Sum Reduction)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOT_IMPORTANCE_PATH, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_horizon_error_plot(horizon_df: pd.DataFrame) -> None:
    """2-panel line plot: MAE (USD/day) and MAPE (%) across Day 1..Day 7."""
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    colors = {"C10_182": "#2563eb", "P3A82": "#dc2626"}

    for route in ["C10_182", "P3A82"]:
        sub = horizon_df[horizon_df["Route"] == route].sort_values("horizon_day")
        axes[0].plot(
            sub["horizon_day"],
            sub["MAE"],
            marker="o",
            linewidth=2.2,
            color=colors[route],
            label=route,
        )
        axes[1].plot(
            sub["horizon_day"],
            sub["MAPE_pct"],
            marker="o",
            linewidth=2.2,
            color=colors[route],
            label=route,
        )

    axes[0].set_title("TFT Test MAE by Forecast Horizon", fontweight="bold")
    axes[0].set_xlabel("Forecast Horizon (Trading Day)")
    axes[0].set_ylabel("MAE (USD/day)")
    axes[0].set_xticks(range(1, 8))
    axes[0].set_xticklabels([f"Day {d}" for d in range(1, 8)])
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[0].legend(frameon=True)

    axes[1].set_title("TFT Test MAPE (%) by Forecast Horizon", fontweight="bold")
    axes[1].set_xlabel("Forecast Horizon (Trading Day)")
    axes[1].set_ylabel("MAPE (%)")
    axes[1].set_xticks(range(1, 8))
    axes[1].set_xticklabels([f"Day {d}" for d in range(1, 8)])
    axes[1].legend(frameon=True)

    fig.suptitle(
        "TFT Forecast Error Profile Across 7-Day Horizon (Untouched Test Set)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(PLOT_HORIZON_PATH, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    torch.set_num_threads(1)

    print(f"Loading artifacts: {ARTIFACTS_PATH}")
    artifacts = torch.load(ARTIFACTS_PATH, map_location="cpu", weights_only=False)
    ckpt_path = artifacts["checkpoint_path"]
    dataset_params = artifacts["dataset_parameters"]
    max_enc = int(artifacts["max_encoder_length"])
    max_pred = int(artifacts["max_prediction_length"])
    quantiles = list(artifacts["quantiles"])
    static_cats = list(artifacts["static_categoricals"])
    known_reals = list(artifacts["time_varying_known_reals"])
    unknown_reals = list(artifacts["time_varying_unknown_reals"])

    print(f"Loading frozen checkpoint: {ckpt_path}")
    print(f"  Best epoch: {artifacts['best_epoch']} | Best val_loss: {artifacts['best_val_loss']:.6f} | Params: {artifacts['trainable_params']:,}")

    raw_df = pd.read_parquet(DATA_PATH)
    df = prepare_features(raw_df, static_cats, known_reals, unknown_reals)

    df_train = df[df["Temporal_Split"] == "train"].copy()
    test_min_idx = int(df[df["Temporal_Split"] == "test"]["time_idx"].min())
    test_max_idx = int(df[df["Temporal_Split"] == "test"]["time_idx"].max())
    print(f"Test time_idx range: {test_min_idx}..{test_max_idx}")

    # Reconstruct frozen training dataset encoders/normalizers and build test dataset
    training = TimeSeriesDataSet.from_parameters(dataset_params, df_train)
    test_dataset = TimeSeriesDataSet.from_dataset(
        training,
        df,
        predict=False,
        stop_randomization=True,
        min_prediction_idx=test_min_idx,
    )
    print(f"Untouched test windows: {len(test_dataset)}")
    assert len(test_dataset) == 40, f"Expected 40 test windows, got {len(test_dataset)}"

    test_loader = test_dataset.to_dataloader(train=False, batch_size=32, num_workers=0)

    best_tft = TemporalFusionTransformer.load_from_checkpoint(
        ckpt_path, map_location="cpu"
    )
    best_tft.eval()

    raw_preds = best_tft.predict(
        test_loader,
        mode="raw",
        return_x=True,
        return_index=True,
        trainer_kwargs={"logger": False, "enable_progress_bar": False, "accelerator": "cpu"},
    )
    pred_tensor = raw_preds.output["prediction"].detach().cpu().numpy()  # (40, 7, 3)
    index_df = raw_preds.index.reset_index(drop=True)

    # Sanity check: outputs should be inverse-transformed log-returns (not z-scores)
    max_abs_lr = float(np.max(np.abs(pred_tensor)))
    print(f"Sanity check — max |predicted 1-step log_return|: {max_abs_lr:.4f}")

    q10_idx = quantiles.index(0.1)
    q50_idx = quantiles.index(0.5)
    q90_idx = quantiles.index(0.9)

    # Lookups for exact USD/day reconstruction and dates
    rate_lookup = (
        df.set_index(["Route", "time_idx"])["Freight_Rate"].astype(np.float64).to_dict()
    )
    date_lookup = (
        df.set_index(["Route", "time_idx"])["Date"].to_dict()
    )

    pred_rows = []
    for row_i, idx_row in index_df.iterrows():
        route = str(idx_row["Route"])
        start_idx = int(idx_row["time_idx"])  # t+1
        origin_idx = start_idx - 1  # t

        y_origin = rate_lookup[(route, origin_idx)]
        origin_date = pd.Timestamp(date_lookup[(route, origin_idx)]).strftime("%Y-%m-%d")

        cum_q10 = np.cumsum(pred_tensor[row_i, :, q10_idx])
        cum_q50 = np.cumsum(pred_tensor[row_i, :, q50_idx])
        cum_q90 = np.cumsum(pred_tensor[row_i, :, q90_idx])

        pred_q10 = y_origin * np.exp(cum_q10)
        pred_q50 = y_origin * np.exp(cum_q50)
        pred_q90 = y_origin * np.exp(cum_q90)

        for h in range(max_pred):
            target_idx = start_idx + h
            target_date = pd.Timestamp(date_lookup[(route, target_idx)]).strftime("%Y-%m-%d")
            actual_rate = rate_lookup[(route, target_idx)]
            pred_rows.append(
                {
                    "Route": route,
                    "origin_date": origin_date,
                    "target_date": target_date,
                    "horizon_day": h + 1,
                    "actual_rate": round(actual_rate, 2),
                    "pred_q10": round(float(pred_q10[h]), 2),
                    "pred_q50": round(float(pred_q50[h]), 2),
                    "pred_q90": round(float(pred_q90[h]), 2),
                    "persistence_pred": round(y_origin, 2),
                }
            )

    pred_df = pd.DataFrame(pred_rows)
    pred_df.to_csv(PREDICTIONS_PATH, index=False)

    # ---- TABLE A: Final Test Metrics Comparison ----
    base_df = pd.read_csv(BASELINE_METRICS_PATH)
    base_test = base_df[base_df["split"] == "test"].copy()
    base_r2_map = compute_baseline_test_r2(raw_df, max_enc, max_pred)

    table_a_rows = []
    for _, row in base_test.iterrows():
        m_name = str(row["model"])
        r_name = str(row["route"])
        table_a_rows.append(
            {
                "model": m_name,
                "split": "test",
                "route": r_name,
                "n_windows": int(row["n_windows"]),
                "MAE": float(row["MAE"]),
                "RMSE": float(row["RMSE"]),
                "MAPE_pct": float(row["MAPE_pct"]),
                "R2": round(base_r2_map[(m_name, r_name)], 4),
                "DirAcc_pct": float(row["DirAcc_pct"]),
                "PI80_Coverage_pct": np.nan,
                "Mean_Interval_Width_USD": np.nan,
            }
        )

    tft_groups = [
        ("ALL", pred_df, len(test_dataset)),
        ("C10_182", pred_df[pred_df["Route"] == "C10_182"], int((index_df["Route"] == "C10_182").sum())),
        ("P3A82", pred_df[pred_df["Route"] == "P3A82"], int((index_df["Route"] == "P3A82").sum())),
    ]
    for r_name, sub_df, n_win in tft_groups:
        m = compute_tft_metrics(sub_df, n_win)
        table_a_rows.append(
            {
                "model": "TFT_Median",
                "split": "test",
                "route": r_name,
                "n_windows": m["n_windows"],
                "MAE": round(m["MAE"], 2),
                "RMSE": round(m["RMSE"], 2),
                "MAPE_pct": round(m["MAPE_pct"], 2),
                "R2": round(m["R2"], 4),
                "DirAcc_pct": round(m["DirAcc_pct"], 2),
                "PI80_Coverage_pct": round(m["PI80_Coverage_pct"], 2),
                "Mean_Interval_Width_USD": round(m["Mean_Interval_Width_USD"], 2),
            }
        )

    table_a = pd.DataFrame(table_a_rows)
    table_a.to_csv(TABLE_A_PATH, index=False)

    # ---- TABLE B: Test Metrics by Horizon ----
    table_b_rows = []
    for route in ["C10_182", "P3A82"]:
        for h in range(1, max_pred + 1):
            sub = pred_df[(pred_df["Route"] == route) & (pred_df["horizon_day"] == h)]
            m = compute_tft_metrics(sub, len(sub))
            table_b_rows.append(
                {
                    "Route": route,
                    "horizon_day": h,
                    "horizon_label": f"Day {h}",
                    "n_windows": m["n_windows"],
                    "MAE": round(m["MAE"], 2),
                    "RMSE": round(m["RMSE"], 2),
                    "MAPE_pct": round(m["MAPE_pct"], 2),
                    "PI80_Coverage_pct": round(m["PI80_Coverage_pct"], 2),
                }
            )
    table_b = pd.DataFrame(table_b_rows)
    table_b.to_csv(TABLE_B_PATH, index=False)

    # ---- Explainability: Variable Importance ----
    interpretation = best_tft.interpret_output(raw_preds.output, reduction="sum")
    imp_rows = []
    group_specs = [
        ("encoder", best_tft.encoder_variables, interpretation["encoder_variables"]),
        ("decoder", best_tft.decoder_variables, interpretation["decoder_variables"]),
        ("static", best_tft.static_variables, interpretation["static_variables"]),
    ]
    for grp_name, var_names, weights_tensor in group_specs:
        w = weights_tensor.detach().cpu().numpy().astype(np.float64)
        total = float(np.sum(w))
        pct = (w / total * 100.0) if total > 0 else np.zeros_like(w)
        order = np.argsort(-pct)
        for idx in order:
            imp_rows.append(
                {
                    "group": grp_name,
                    "variable": str(var_names[idx]),
                    "raw_weight_sum": round(float(w[idx]), 4),
                    "importance_pct": round(float(pct[idx]), 2),
                }
            )
    imp_df = pd.DataFrame(imp_rows)
    imp_df.to_csv(IMPORTANCE_PATH, index=False)

    # ---- Visualizations ----
    make_forecast_plot(pred_df)
    make_importance_plot(imp_df)
    make_horizon_error_plot(table_b)

    # ---- Terminal Report ----
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 160)

    print("\n" + "=" * 108)
    print("TABLE A: FINAL UNTOUCHED TEST SET METRICS COMPARISON (40 WINDOWS: 20 C10_182, 20 P3A82)")
    print("=" * 108)
    print(table_a.to_string(index=False))

    print("\n" + "=" * 84)
    print("TABLE B: TFT TEST METRICS BY FORECAST HORIZON (DAY 1 TO DAY 7)")
    print("=" * 84)
    print(table_b.to_string(index=False))

    print("\n" + "=" * 72)
    print("TFT VARIABLE IMPORTANCE WEIGHTS (TEST SET, SUM REDUCTION)")
    print("=" * 72)
    print(imp_df.to_string(index=False))

    print("\nSaved outputs:")
    for p in [
        TABLE_A_PATH,
        TABLE_B_PATH,
        PREDICTIONS_PATH,
        IMPORTANCE_PATH,
        PLOT_FORECAST_PATH,
        PLOT_IMPORTANCE_PATH,
        PLOT_HORIZON_PATH,
    ]:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
