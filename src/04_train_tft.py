"""Step 3: Temporal Fusion Transformer (TFT) Training & Validation Verification."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MPLCONFIGDIR"] = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".mplconfig"
)

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import torch
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss

warnings.filterwarnings("ignore", category=UserWarning)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "clean_tft_dataset.parquet"
CHECKPOINT_DIR = ROOT_DIR / "outputs" / "checkpoints"
ARTIFACTS_PATH = ROOT_DIR / "outputs" / "tft_artifacts.pt"

MAX_ENCODER_LENGTH = 14
MAX_PREDICTION_LENGTH = 7
BATCH_SIZE = 16
QUANTILES = [0.1, 0.5, 0.9]

STATIC_CATEGORICALS = [
    "Route",
    "Vessel_Type",
    "Cargo_Type",
    "Loading_Port",
    "Destination_Port",
]

TIME_VARYING_KNOWN_REALS = [
    "time_idx",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
]

TIME_VARYING_UNKNOWN_REALS = [
    "log_return",
    "Freight_Rate",
    "Bid_Ask_Spread",
    "BDI",
    "VLSFO_Singapore",
    "Iron_Ore_62Fe_USD_dmt",
    "Newcastle_Coal_Price_USD",
]


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical calendar features and per-route 1-step log returns."""
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Route", "time_idx"]).reset_index(drop=True)

    # Smooth cyclical calendar encodings
    dow = df["Date"].dt.dayofweek.astype(np.float64)
    doy = df["Date"].dt.dayofyear.astype(np.float64)
    df["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    df["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

    # Daily 1-step log-return per Route (time_idx == 0 filled with 0.0)
    df["log_return"] = (
        df.groupby("Route")["Freight_Rate"]
        .transform(lambda s: np.log(s / s.shift(1)))
        .fillna(0.0)
    )

    # Ensure categoricals are strings and numerics are float32/float64
    for col in STATIC_CATEGORICALS:
        df[col] = df[col].astype(str)
    df["time_idx"] = df["time_idx"].astype(int)
    for col in TIME_VARYING_KNOWN_REALS[1:] + TIME_VARYING_UNKNOWN_REALS:
        df[col] = df[col].astype(np.float32)

    return df


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_origin: np.ndarray
) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), and Directional Accuracy (%)."""
    errors = y_pred - y_true
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mape = float(np.mean(np.abs(errors) / np.maximum(np.abs(y_true), 1e-8)) * 100.0)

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
    seed_everything(42, workers=True)
    torch.set_num_threads(1)

    print(f"Loading cleaned dataset: {DATA_PATH}")
    raw_df = pd.read_parquet(DATA_PATH)
    df = prepare_features(raw_df)

    df_train = df[df["Temporal_Split"] == "train"].copy()
    df_train_val = df[df["Temporal_Split"].isin(["train", "validation"])].copy()

    val_min_idx = int(df[df["Temporal_Split"] == "validation"]["time_idx"].min())
    val_max_idx = int(df[df["Temporal_Split"] == "validation"]["time_idx"].max())
    train_max_idx = int(df_train["time_idx"].max())
    print(f"Train time_idx max: {train_max_idx}")
    print(f"Validation time_idx range: {val_min_idx}..{val_max_idx}")

    # Build training TimeSeriesDataSet strictly on train split
    training = TimeSeriesDataSet(
        df_train,
        time_idx="time_idx",
        target="log_return",
        group_ids=["Route"],
        min_encoder_length=MAX_ENCODER_LENGTH,
        max_encoder_length=MAX_ENCODER_LENGTH,
        min_prediction_length=MAX_PREDICTION_LENGTH,
        max_prediction_length=MAX_PREDICTION_LENGTH,
        static_categoricals=STATIC_CATEGORICALS,
        time_varying_known_reals=TIME_VARYING_KNOWN_REALS,
        time_varying_unknown_reals=TIME_VARYING_UNKNOWN_REALS,
        target_normalizer=GroupNormalizer(groups=["Route"]),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )

    # Validation dataset: every prediction horizon (t+1..t+7) strictly inside validation split
    validation = TimeSeriesDataSet.from_dataset(
        training,
        df_train_val,
        predict=False,
        stop_randomization=True,
        min_prediction_idx=val_min_idx,
    )

    print(f"Training windows  : {len(training)}")
    print(f"Validation windows: {len(validation)}")
    assert len(validation) == 38, f"Expected 38 validation windows, got {len(validation)}"

    train_loader = training.to_dataloader(
        train=True, batch_size=BATCH_SIZE, num_workers=0
    )
    val_loader = validation.to_dataloader(
        train=False, batch_size=BATCH_SIZE, num_workers=0
    )

    # Configure compact Temporal Fusion Transformer right-sized for 192 train windows
    tft = TemporalFusionTransformer.from_dataset(
        training,
        hidden_size=8,
        attention_head_size=1,
        dropout=0.35,
        hidden_continuous_size=4,
        output_size=len(QUANTILES),
        loss=QuantileLoss(quantiles=QUANTILES),
        learning_rate=8e-4,
        weight_decay=1e-2,
        reduce_on_plateau_patience=4,
    )
    n_trainable = sum(p.numel() for p in tft.parameters() if p.requires_grad)
    print(f"TFT trainable parameters: {n_trainable:,}")

    # Clean old best_tft checkpoint so filename is deterministic
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best_ckpt_target = CHECKPOINT_DIR / "best_tft.ckpt"
    if best_ckpt_target.exists():
        best_ckpt_target.unlink()

    early_stop = EarlyStopping(monitor="val_loss", patience=15, mode="min")
    checkpoint_cb = ModelCheckpoint(
        dirpath=str(CHECKPOINT_DIR),
        filename="best_tft",
        monitor="val_loss",
        mode="min",
    )

    trainer = Trainer(
        max_epochs=80,
        accelerator="cpu",
        gradient_clip_val=0.5,
        callbacks=[early_stop, checkpoint_cb],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )

    print("\nTraining TFT on CPU (max_epochs=80, early stopping patience=15, batch_size=16)...")
    trainer.fit(tft, train_dataloaders=train_loader, val_dataloaders=val_loader)

    best_ckpt_path = checkpoint_cb.best_model_path
    best_val_loss = float(checkpoint_cb.best_model_score.item())
    ckpt_meta = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    best_epoch = int(ckpt_meta.get("epoch", -1))

    print(f"Training finished at epoch {trainer.current_epoch}.")
    print(f"Best checkpoint : {best_ckpt_path}")
    print(f"Best epoch      : {best_epoch}")
    print(f"Best val_loss   : {best_val_loss:.6f}")

    # Save dataset parameters and checkpoint path
    artifacts = {
        "checkpoint_path": str(best_ckpt_path),
        "dataset_parameters": training.get_parameters(),
        "max_encoder_length": MAX_ENCODER_LENGTH,
        "max_prediction_length": MAX_PREDICTION_LENGTH,
        "quantiles": QUANTILES,
        "static_categoricals": STATIC_CATEGORICALS,
        "time_varying_known_reals": TIME_VARYING_KNOWN_REALS,
        "time_varying_unknown_reals": TIME_VARYING_UNKNOWN_REALS,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "trainable_params": n_trainable,
    }
    torch.save(artifacts, ARTIFACTS_PATH)
    print(f"Saved artifacts : {ARTIFACTS_PATH}")

    # Load best checkpoint and run validation check in USD/day
    best_tft = TemporalFusionTransformer.load_from_checkpoint(
        best_ckpt_path, map_location="cpu"
    )
    best_tft.eval()

    raw_preds = best_tft.predict(
        val_loader,
        mode="quantiles",
        return_index=True,
        trainer_kwargs={"logger": False, "enable_progress_bar": False, "accelerator": "cpu"},
    )
    pred_quantiles = raw_preds.output.detach().cpu().numpy()  # (N, 7, 3)
    index_df = raw_preds.index.reset_index(drop=True)
    median_idx = QUANTILES.index(0.5)
    pred_log_ret = pred_quantiles[:, :, median_idx]  # (N, 7)

    # Map (Route, time_idx) -> raw Freight_Rate for exact USD/day reconstruction
    rate_lookup = (
        df.set_index(["Route", "time_idx"])["Freight_Rate"].astype(np.float64).to_dict()
    )

    y_true_list, y_pred_list, y_origin_list, routes_list = [], [], [], []
    for row_i, idx_row in index_df.iterrows():
        route = str(idx_row["Route"])
        start_idx = int(idx_row["time_idx"])  # t+1
        origin_idx = start_idx - 1  # t

        y_origin = rate_lookup[(route, origin_idx)]
        y_true = np.array(
            [rate_lookup[(route, start_idx + h)] for h in range(MAX_PREDICTION_LENGTH)],
            dtype=np.float64,
        )
        cum_log_ret = np.cumsum(pred_log_ret[row_i])
        y_pred = y_origin * np.exp(cum_log_ret)

        y_true_list.append(y_true)
        y_pred_list.append(y_pred)
        y_origin_list.append(y_origin)
        routes_list.append(route)

    y_true_arr = np.vstack(y_true_list)
    y_pred_arr = np.vstack(y_pred_list)
    y_origin_arr = np.asarray(y_origin_list, dtype=np.float64)
    routes_arr = np.asarray(routes_list)

    rows = [
        {"model": "TFT_Median", "split": "validation", "route": "ALL", **compute_metrics(y_true_arr, y_pred_arr, y_origin_arr)}
    ]
    for route in sorted(np.unique(routes_arr)):
        mask = routes_arr == route
        rows.append(
            {
                "model": "TFT_Median",
                "split": "validation",
                "route": str(route),
                **compute_metrics(y_true_arr[mask], y_pred_arr[mask], y_origin_arr[mask]),
            }
        )

    metrics_df = pd.DataFrame(rows)
    for col in ("MAE", "RMSE", "MAPE_pct", "DirAcc_pct"):
        metrics_df[col] = metrics_df[col].round(2)

    print("\n" + "=" * 84)
    print("TFT VALIDATION COMPARISON (RECONSTRUCTED FREIGHT_RATE IN USD/DAY)")
    print("=" * 84)
    baseline_path = ROOT_DIR / "outputs" / "baseline_metrics.csv"
    if baseline_path.exists():
        base_df = pd.read_csv(baseline_path)
        val_base_df = base_df[base_df["split"] == "validation"]
        compare_df = pd.concat([val_base_df, metrics_df], ignore_index=True)
        print(compare_df.to_string(index=False))
    else:
        print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
