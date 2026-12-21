"""Step 5: Live 7-Day Forward Forecast & Chartering Voyage Decision Engine."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MPLCONFIGDIR"] = ".mplconfig"

import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import torch
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet

warnings.filterwarnings("ignore", category=UserWarning)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "clean_tft_dataset.parquet"
CHECKPOINT_PATH = ROOT_DIR / "outputs" / "checkpoints" / "best_tft.ckpt"
ARTIFACTS_PATH = ROOT_DIR / "outputs" / "tft_artifacts.pt"
IMPORTANCE_PATH = ROOT_DIR / "outputs" / "tft_feature_importance.csv"

ROUTE_SPECS = {
    "C10_182": {
        "label": "Capesize (180,000 DWT)",
        "cargo_mt": 170000.0,
        "distance_nm": 4500.0,
        "fuel_mt_per_day": 45.0,
    },
    "P3A82": {
        "label": "Panamax (82,000 DWT)",
        "cargo_mt": 75000.0,
        "distance_nm": 3200.0,
        "fuel_mt_per_day": 28.0,
    },
}

CALENDAR_TIME_VARS = {
    "time_idx",
    "relative_time_idx",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
}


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


def build_inference_frame(
    df: pd.DataFrame,
    routes: list[str],
    max_encoder_length: int,
    max_prediction_length: int,
    static_categoricals: list[str],
    time_varying_known_reals: list[str],
    time_varying_unknown_reals: list[str],
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Slice latest 14 trading days per route and append 7 future decoder business days."""
    frames = []
    origin_info: dict[str, dict] = {}

    for route in routes:
        g = df[df["Route"] == route].sort_values("time_idx").tail(max_encoder_length).copy()
        if len(g) < max_encoder_length:
            raise ValueError(
                f"Route {route} has only {len(g)} rows; need {max_encoder_length}."
            )

        last_row = g.iloc[-1]
        last_date = pd.Timestamp(last_row["Date"])
        last_idx = int(last_row["time_idx"])
        origin_info[route] = {
            "origin_date": last_date,
            "origin_idx": last_idx,
            "origin_rate": float(last_row["Freight_Rate"]),
            "vlsfo_price": float(last_row["VLSFO_Singapore"]),
            "loading_port": str(last_row["Loading_Port"]),
            "destination_port": str(last_row["Destination_Port"]),
            "cargo_type": str(last_row["Cargo_Type"]),
        }

        future_dates = pd.bdate_range(
            start=last_date + pd.Timedelta(days=1), periods=max_prediction_length
        )
        future_rows = []
        for h, fdate in enumerate(future_dates, start=1):
            row = last_row.to_dict()
            row["Date"] = fdate
            row["time_idx"] = last_idx + h
            dow = float(fdate.dayofweek)
            doy = float(fdate.dayofyear)
            row["dow_sin"] = float(np.sin(2.0 * np.pi * dow / 7.0))
            row["dow_cos"] = float(np.cos(2.0 * np.pi * dow / 7.0))
            row["doy_sin"] = float(np.sin(2.0 * np.pi * doy / 365.25))
            row["doy_cos"] = float(np.cos(2.0 * np.pi * doy / 365.25))
            row["log_return"] = 0.0
            future_rows.append(row)

        future_df = pd.DataFrame(future_rows)
        for col in static_categoricals:
            future_df[col] = future_df[col].astype(str)
        future_df["time_idx"] = future_df["time_idx"].astype(int)
        for col in time_varying_known_reals[1:] + time_varying_unknown_reals:
            future_df[col] = future_df[col].astype(np.float32)

        frames.append(g)
        frames.append(future_df)

    combined = pd.concat(frames, ignore_index=True)
    return combined, origin_info


def get_top_market_drivers(importance_df: pd.DataFrame, top_n: int = 3) -> list[tuple[str, float]]:
    """Return top N encoder market drivers (excluding time/calendar encodings)."""
    enc = importance_df[
        (importance_df["group"] == "encoder")
        & (~importance_df["variable"].isin(CALENDAR_TIME_VARS))
    ].sort_values("importance_pct", ascending=False)
    return [
        (str(row["variable"]), float(row["importance_pct"]))
        for _, row in enc.head(top_n).iterrows()
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="7-Day Forward TFT Forecast & Chartering Decision Report"
    )
    parser.add_argument(
        "--route",
        choices=list(ROUTE_SPECS.keys()),
        default="C10_182",
        help="Target freight route (default: C10_182)",
    )
    parser.add_argument(
        "--cargo_mt",
        type=float,
        default=None,
        help="Cargo quantity in metric tonnes (route-aware default)",
    )
    parser.add_argument(
        "--distance_nm",
        type=float,
        default=None,
        help="Voyage distance in nautical miles (route-aware default)",
    )
    parser.add_argument(
        "--speed_knots",
        type=float,
        default=12.0,
        help="Average vessel service speed in knots (default: 12.0)",
    )
    parser.add_argument(
        "--port_days",
        type=float,
        default=4.0,
        help="Total load + discharge port days (default: 4.0)",
    )
    parser.add_argument(
        "--fuel_mt_per_day",
        type=float,
        default=None,
        help="VLSFO fuel consumption in MT/day at sea (route-aware default)",
    )
    args = parser.parse_args()

    spec = ROUTE_SPECS[args.route]
    if args.cargo_mt is None:
        args.cargo_mt = spec["cargo_mt"]
    if args.distance_nm is None:
        args.distance_nm = spec["distance_nm"]
    if args.fuel_mt_per_day is None:
        args.fuel_mt_per_day = spec["fuel_mt_per_day"]
    return args


def main() -> None:
    torch.set_num_threads(1)
    args = parse_args()
    route = args.route
    spec = ROUTE_SPECS[route]

    artifacts = torch.load(ARTIFACTS_PATH, map_location="cpu", weights_only=False)
    dataset_params = artifacts["dataset_parameters"]
    max_enc = int(artifacts["max_encoder_length"])
    max_pred = int(artifacts["max_prediction_length"])
    quantiles = list(artifacts["quantiles"])
    static_cats = list(artifacts["static_categoricals"])
    known_reals = list(artifacts["time_varying_known_reals"])
    unknown_reals = list(artifacts["time_varying_unknown_reals"])

    raw_df = pd.read_parquet(DATA_PATH)
    df = prepare_features(raw_df, static_cats, known_reals, unknown_reals)
    importance_df = pd.read_csv(IMPORTANCE_PATH)

    all_routes = ["C10_182", "P3A82"]
    infer_df, origin_info = build_inference_frame(
        df=df,
        routes=all_routes,
        max_encoder_length=max_enc,
        max_prediction_length=max_pred,
        static_categoricals=static_cats,
        time_varying_known_reals=known_reals,
        time_varying_unknown_reals=unknown_reals,
    )

    predict_dataset = TimeSeriesDataSet.from_parameters(
        dataset_params,
        infer_df,
        predict=True,
        stop_randomization=True,
    )
    predict_loader = predict_dataset.to_dataloader(
        train=False, batch_size=len(all_routes), num_workers=0
    )

    best_tft = TemporalFusionTransformer.load_from_checkpoint(
        str(CHECKPOINT_PATH), map_location="cpu"
    )
    best_tft.eval()

    raw_preds = best_tft.predict(
        predict_loader,
        mode="quantiles",
        return_index=True,
        trainer_kwargs={
            "logger": False,
            "enable_progress_bar": False,
            "accelerator": "cpu",
        },
    )
    pred_tensor = raw_preds.output.detach().cpu().numpy()  # (2, 7, 3)
    index_df = raw_preds.index.reset_index(drop=True)

    q10_idx = quantiles.index(0.1)
    q50_idx = quantiles.index(0.5)
    q90_idx = quantiles.index(0.9)

    # Locate the requested route's forecast row
    route_matches = index_df.index[index_df["Route"].astype(str) == route].tolist()
    if not route_matches:
        raise RuntimeError(f"Route {route} not found in prediction index.")
    row_i = route_matches[0]

    info = origin_info[route]
    y_t = info["origin_rate"]
    origin_date = info["origin_date"]
    vlsfo_price = info["vlsfo_price"]

    pred_q10 = y_t * np.exp(np.cumsum(pred_tensor[row_i, :, q10_idx]))
    pred_q50 = y_t * np.exp(np.cumsum(pred_tensor[row_i, :, q50_idx]))
    pred_q90 = y_t * np.exp(np.cumsum(pred_tensor[row_i, :, q90_idx]))

    future_dates = pd.bdate_range(
        start=origin_date + pd.Timedelta(days=1), periods=max_pred
    )

    # Voyage economics — Side-by-Side Scenario Costing (Immediate vs. Delayed Fix)
    sea_days = args.distance_nm / (args.speed_knots * 24.0)
    total_voyage_days = sea_days + args.port_days

    avg_q10 = float(np.mean(pred_q10))
    avg_q50 = float(np.mean(pred_q50))
    avg_q90 = float(np.mean(pred_q90))

    bunker_mt = sea_days * args.fuel_mt_per_day
    bunker_cost = bunker_mt * vlsfo_price

    # Scenario A: Fix Now (Day 1 Hire Rate)
    day1_q10, day1_q50, day1_q90 = float(pred_q10[0]), float(pred_q50[0]), float(pred_q90[0])
    a_hire_q10 = day1_q10 * total_voyage_days
    a_hire_q50 = day1_q50 * total_voyage_days
    a_hire_q90 = day1_q90 * total_voyage_days
    a_tot_q10 = a_hire_q10 + bunker_cost
    a_tot_q50 = a_hire_q50 + bunker_cost
    a_tot_q90 = a_hire_q90 + bunker_cost
    a_cpm_q10 = a_tot_q10 / args.cargo_mt
    a_cpm_q50 = a_tot_q50 / args.cargo_mt
    a_cpm_q90 = a_tot_q90 / args.cargo_mt

    # Scenario B: Delayed Fixture (Days 5-7 Avg Hire Rate)
    d57_q10 = float(np.mean(pred_q10[4:7]))
    d57_q50 = float(np.mean(pred_q50[4:7]))
    d57_q90 = float(np.mean(pred_q90[4:7]))
    b_hire_q10 = d57_q10 * total_voyage_days
    b_hire_q50 = d57_q50 * total_voyage_days
    b_hire_q90 = d57_q90 * total_voyage_days
    b_tot_q10 = b_hire_q10 + bunker_cost
    b_tot_q50 = b_hire_q50 + bunker_cost
    b_tot_q90 = b_hire_q90 + bunker_cost
    b_cpm_q10 = b_tot_q10 / args.cargo_mt
    b_cpm_q50 = b_tot_q50 / args.cargo_mt
    b_cpm_q90 = b_tot_q90 / args.cargo_mt

    # Net cost difference (Scenario B - Scenario A)
    diff_hire_q50 = b_hire_q50 - a_hire_q50
    diff_tot_q10 = b_tot_q10 - a_tot_q10
    diff_tot_q50 = b_tot_q50 - a_tot_q50
    diff_tot_q90 = b_tot_q90 - a_tot_q90
    diff_cpm_q50 = b_cpm_q50 - a_cpm_q50

    # Uncertainty-aware market-timing recommendation
    pct_move = (d57_q50 - day1_q50) / day1_q50 * 100.0
    spread_usd = float(pred_q90[6] - pred_q10[6])
    spread_pct = spread_usd / y_t * 100.0

    if pct_move > 2.0 and spread_pct <= 35.0:
        signal = "FIX NOW"
        rationale = (
            f"Projected rate rise of +{pct_move:.2f}% by Days 5-7 with contained volatility "
            f"(Day 7 spread {spread_pct:.1f}% <= 35%); delaying exposes ~${diff_tot_q50:,.0f} extra hire cost."
        )
    elif pct_move > 2.0 and spread_pct > 35.0:
        signal = "FIX NOW (HIGH VOLATILITY — HEDGE / PARTIAL COVER)"
        rationale = (
            f"Projected rate rise of +{pct_move:.2f}% by Days 5-7 but elevated Day 7 spread "
            f"({spread_pct:.1f}% > 35%); lock in partial cover or hedge exposure (~${diff_tot_q50:,.0f} median delta)."
        )
    elif pct_move < -2.0 and spread_pct <= 35.0:
        signal = "WAIT / DEFER FIXTURE"
        rationale = (
            f"Projected rate drop of {pct_move:.2f}% by Days 5-7 with contained volatility "
            f"(Day 7 spread {spread_pct:.1f}% <= 35%); waiting may save ~${abs(diff_tot_q50):,.0f}."
        )
    elif pct_move < -2.0 and spread_pct > 35.0:
        signal = "MONITOR CLOSELY (HIGH UNCERTAINTY)"
        rationale = (
            f"Projected rate drop of {pct_move:.2f}% by Days 5-7, but wide Day 7 spread "
            f"({spread_pct:.1f}% > 35%) signals elevated upside risk; monitor daily before deferring."
        )
    else:
        signal = "NEUTRAL / FLEXIBLE"
        rationale = (
            f"Projected move of {pct_move:+.2f}% is within ±2% threshold "
            f"(est. ${diff_tot_q50:+,.0f} median impact; Day 7 spread {spread_pct:.1f}% of spot)."
        )

    top_drivers = get_top_market_drivers(importance_df, top_n=3)

    # Print formatted Chartering Decision Report
    sep = "=" * 86
    sub_sep = "-" * 86
    print(sep)
    print(f"CHARTERING DECISION REPORT — {route} | {spec['label']}")
    print(sep)
    print(f"Corridor         : {info['loading_port']} -> {info['destination_port']} ({info['cargo_type']})")
    print(f"Forecast Origin  : {origin_date.strftime('%Y-%m-%d')} | Spot Hire (y_t): ${y_t:,.2f}/day")
    print(f"Bunker Reference : VLSFO Singapore = ${vlsfo_price:,.2f}/MT (latest dataset close)")
    print(f"Voyage Inputs    : {args.cargo_mt:,.0f} MT | {args.distance_nm:,.0f} nm | {args.speed_knots:.1f} kn | {args.port_days:.1f} port d | {args.fuel_mt_per_day:.1f} MT/d")

    print("\n" + sub_sep)
    print("1. 7-DAY FORWARD HIRE CURVE (USD/day)")
    print(sub_sep)
    print(f"{'Day':<8} {'Date':<12} {'q10 (Pessimistic)':>18} {'q50 (Median)':>18} {'q90 (Optimistic)':>18}")
    for h in range(max_pred):
        print(
            f"Day {h + 1:<4} {future_dates[h].strftime('%Y-%m-%d'):<12} "
            f"${pred_q10[h]:>17,.2f} ${pred_q50[h]:>17,.2f} ${pred_q90[h]:>17,.2f}"
        )
    print(
        f"{'Avg':<8} {'7-Day Mean':<12} "
        f"${avg_q10:>17,.2f} ${avg_q50:>17,.2f} ${avg_q90:>17,.2f}"
    )

    print("\n" + sub_sep)
    print("2. VOYAGE ECONOMICS BREAKDOWN — SIDE-BY-SIDE SCENARIO COSTING")
    print(sub_sep)
    print(f"Sea Days: {sea_days:.2f} d  |  Port Days: {args.port_days:.2f} d  |  Total Voyage Days: {total_voyage_days:.2f} d")
    print(f"Bunker Fuel (sea days): {bunker_mt:,.1f} MT @ ${vlsfo_price:,.2f}/MT = ${bunker_cost:,.2f}\n")
    print(f"{'Metric':<30} {'Scenario A: Fix Now':>20} {'Scenario B: Delayed':>20} {'Net Delta (B - A)':>16}")
    print(f"{'':<30} {'(Day 1 Hire Rate)':>20} {'(Days 5-7 Avg)':>20} {'':>16}")
    print(sub_sep)
    print(f"{'Hire Rate q50 ($/day)':<30} ${day1_q50:>19,.2f} ${d57_q50:>19,.2f} ${d57_q50 - day1_q50:>+15,.2f}")
    print(f"{'Charter Hire q50 ($)':<30} ${a_hire_q50:>19,.2f} ${b_hire_q50:>19,.2f} ${diff_hire_q50:>+15,.2f}")
    print(f"{'Bunker Fuel ($)':<30} ${bunker_cost:>19,.2f} ${bunker_cost:>19,.2f} ${0.0:>+15,.2f}")
    print(f"{'Total Voyage Cost q50 ($)':<30} ${a_tot_q50:>19,.2f} ${b_tot_q50:>19,.2f} ${diff_tot_q50:>+15,.2f}")
    print(f"{'Total Cost [q10, q90] ($)':<30} {'[' + f'${a_tot_q10:,.0f}, ${a_tot_q90:,.0f}' + ']':>20} {'[' + f'${b_tot_q10:,.0f}, ${b_tot_q90:,.0f}' + ']':>20} {'':>16}")
    print(f"{'Delta Range [q10, q90] ($)':<30} {'':>20} {'':>20} ${diff_tot_q10:>+,.0f} / ${diff_tot_q90:>+,.0f}")
    print(f"{'Delivered $/MT (q50)':<30} ${a_cpm_q50:>19,.2f} ${b_cpm_q50:>19,.2f} ${diff_cpm_q50:>+15,.2f}")
    print(f"{'Delivered $/MT [q10, q90]':<30} {'[' + f'${a_cpm_q10:.2f}, ${a_cpm_q90:.2f}' + ']':>20} {'[' + f'${b_cpm_q10:.2f}, ${b_cpm_q90:.2f}' + ']':>20} {'':>16}")

    print("\n" + sub_sep)
    print("3. CHARTERING MARKET-TIMING RECOMMENDATION (UNCERTAINTY-AWARE)")
    print(sub_sep)
    print(f"Day 1 Median Hire (q50)            : ${day1_q50:,.2f}/day")
    print(f"Day 5-7 Avg Median Hire (q50)      : ${d57_q50:,.2f}/day")
    print(f"Projected Move (Day 1 -> Days 5-7) : {pct_move:+.2f}%  (${d57_q50 - day1_q50:+,.2f}/day | ${diff_tot_q50:+,.0f} voyage impact)")
    print(f"Day 7 80% Interval Spread (q90-q10): ${spread_usd:,.2f}/day  ({spread_pct:.2f}% of spot ${y_t:,.2f}/day)")
    print(f"Recommendation                     : {signal}")
    print(f"Rationale                          : {rationale}")
    print("Top 3 TFT Encoder Market Drivers (excl. time/calendar encodings):")
    for rank, (var_name, imp_pct) in enumerate(top_drivers, start=1):
        print(f"  {rank}. {var_name:<28} ({imp_pct:.2f}% importance)")
    print(sep)


if __name__ == "__main__":
    main()
