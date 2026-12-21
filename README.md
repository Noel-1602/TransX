# TransX — Dry-Bulk Freight Rate Forecasting (TFT)

Standalone multi-horizon **Temporal Fusion Transformer (TFT)** forecasting pipeline built from scratch for dry-bulk freight rates on two routes:
- **`C10_182`** (Capesize, Iron Ore/Met Coal, DBCT/Hay Point → Qingdao)
- **`P3A82`** (Panamax, Coal, Indonesia/Australia → China/East Asia)

The pipeline uses a **14-trading-day encoder window** (`max_encoder_length=14`) to predict a **7-trading-day horizon** (`max_prediction_length=7`, `t+1` to `t+7`) over daily 1-step log-returns, reconstructing `Freight_Rate` levels (USD/day) with calibrated 80% prediction intervals (`q10`, `q50`, `q90`).

## Pipeline Execution Order

All scripts run standalone on macOS (Apple Silicon) CPU with `OMP_NUM_THREADS=1`:

```bash
# 1. Audit raw dataset (shape, splits, missing values, Voyage_Distance_nm check)
.venv/bin/python src/01_audit.py

# 2. Causal data preparation (no leakage: ffill + train-only medians, continuous time_idx)
.venv/bin/python src/02_prepare_data.py

# 3. Benchmark baselines (Naive Persistence & Per-Route Log-Return Multi-Output Ridge)
.venv/bin/python src/03_baselines.py

# 4. Train right-sized TFT (9,218 trainable params, QuantileLoss [0.1, 0.5, 0.9])
.venv/bin/python src/04_train_tft.py

# 5. Final untouched test evaluation, variable importance & report charts
.venv/bin/python src/05_evaluate.py
```

## Untouched Test Set Results (40 Rolling Windows: 20 `C10_182`, 20 `P3A82`)

| Model | Route | MAE (USD/day) | RMSE (USD/day) | MAPE (%) | R² | DirAcc (%) | PI80 Coverage (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Naive_Persistence` | `ALL` | 3,619.46 | 5,891.55 | 9.70 | 0.8080 | 0.00 | — |
| `Ridge_Regression` | `ALL` | 4,584.13 | 8,140.61 | 11.53 | 0.6335 | 53.21 | — |
| **`TFT_Median`** | **`ALL`** | **3,533.88** | **5,847.12** | **9.30** | **0.8109** | **66.79** | **82.14** |
| `Naive_Persistence` | `C10_182` | 6,426.81 | 8,272.51 | 14.62 | -1.0865 | 0.00 | — |
| `Ridge_Regression` | `C10_182` | 8,356.77 | 11,459.11 | 18.38 | -3.0035 | 41.43 | — |
| **`TFT_Median`** | **`C10_182`** | **6,386.77** | **8,227.36** | **14.58** | **-1.0638** | **58.57** | **75.00** |
| `Naive_Persistence` | `P3A82` | 812.11 | 993.12 | 4.79 | -0.0495 | 0.00 | — |
| `Ridge_Regression` | `P3A82` | 811.49 | 1,108.15 | 4.68 | -0.3067 | 65.00 | — |
| **`TFT_Median`** | **`P3A82`** | **680.99** | **829.48** | **4.03** | **0.2678** | **75.00** | **89.29** |

## Key Artifacts
- `data/freight_dataset.csv` — read-only raw dataset
- `data/clean_tft_dataset.parquet` — cleaned, leak-free dataset (334 rows × 22 cols)
- `outputs/checkpoints/best_tft.ckpt` & `outputs/tft_artifacts.pt` — frozen best TFT model (epoch 49, `val_loss=0.023389`)
- `outputs/final_test_metrics.csv`, `outputs/test_metrics_by_horizon.csv`, `outputs/tft_test_predictions.csv`, `outputs/tft_feature_importance.csv`
- `outputs/test_forecast_actual_vs_pred.png`, `outputs/tft_variable_importance.png`, `outputs/horizon_error_profile.png`
