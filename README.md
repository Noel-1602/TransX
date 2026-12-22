# TransX — Dry-Bulk Freight Rate Forecasting & Chartering Decision Engine

**TransX** is a standalone multi-horizon **Temporal Fusion Transformer (TFT)** forecasting and chartering decision pipeline for dry-bulk maritime freight rates across two major Pacific corridors:
- **`C10_182`** — Capesize (180,000 DWT), Iron Ore / Met Coal, DBCT / Hay Point → Qingdao
- **`P3A82`** — Panamax (82,000 DWT), Coal, Indonesia / Australia → China / East Asia

Using a **14-trading-day encoder window** (`max_encoder_length=14`) and a **7-trading-day forecast horizon** (`max_prediction_length=7`, `t+1` to `t+7`), the model predicts daily 1-step log-returns and reconstructs `Freight_Rate` levels (USD/day) with calibrated 80% prediction intervals (`q10`, `q50`, `q90`). On top of the frozen TFT model, a voyage decision engine (`src/06_predict_voyage.py`) translates the 7-day quantile curves into side-by-side chartering economics (immediate vs. delayed fixture) and uncertainty-aware market-timing recommendations.

---

## TFT Architecture & Feature Design

To prevent overfitting on a compact dataset (192 training windows, 38 validation windows, 40 test windows), the model uses a right-sized **Temporal Fusion Transformer** (**9,218 trainable parameters**):

- **Core Hyperparameters**: `hidden_size=8`, `attention_head_size=1`, `hidden_continuous_size=4`, `dropout=0.35`, `learning_rate=8e-4`, `weight_decay=1e-2`, `gradient_clip_val=0.5`, `batch_size=16`.
- **Target & Normalization**: Predicts daily 1-step `log_return` normalized per route via `GroupNormalizer(groups=["Route"])`, trained with `QuantileLoss(quantiles=[0.1, 0.5, 0.9])` (early stopping patience 15, best checkpoint at epoch 49 with `val_loss=0.023389`).
- **USD/Day Reconstruction**: Predicted quantile log-returns are cumulatively summed over `h = 1..7` and exponentiated from the spot origin rate $y_t$:
  $$\hat{y}_{t+h}^{(q)} = y_t \cdot \exp\left(\sum_{k=1}^{h} \widehat{\Delta \log y}_{t+k}^{(q)}\right)$$
- **Input Variable Groups**:
  - **Static Categoricals**: `Route`, `Vessel_Type`, `Cargo_Type`, `Loading_Port`, `Destination_Port` (plus automatic encoder length and `GroupNormalizer` scale/center metadata).
  - **Time-Varying Known Reals** (encoder + 7-day decoder): `time_idx`, `relative_time_idx`, and cyclical calendar encodings (`dow_sin`, `dow_cos`, `doy_sin`, `doy_cos`).
  - **Time-Varying Unknown Reals** (14-day encoder only): `log_return`, `Freight_Rate`, `Bid_Ask_Spread`, `BDI`, `VLSFO_Singapore`, `Iron_Ore_62Fe_USD_dmt`, `Newcastle_Coal_Price_USD`.
- **Network Flow**: Variable Selection Networks (VSNs) weight static, historical, and known future inputs at each step; an LSTM encoder–decoder models local sequential dynamics; and Interpretable Multi-Head Self-Attention captures multi-day dependencies across the 7-day horizon before projecting to the three quantile heads (`q10`, `q50`, `q90`).

---

## Setup & Usage (All Platforms)

All scripts run on CPU (`accelerator="cpu"`, `OMP_NUM_THREADS=1` set internally). Python **3.10+** is recommended.

### 1. Create a Virtual Environment & Install Dependencies

**macOS (zsh/bash):**
```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

**Linux (bash/zsh):**
```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\pip.exe install -r requirements.txt
```

> **Note:** In the commands below, substitute `.venv\Scripts\python.exe` for `.venv/bin/python` if running on Windows.

### 2. Run the Full Pipeline

```bash
# 1. Audit raw dataset (shape, temporal splits, missing values)
.venv/bin/python src/01_audit.py

# 2. Causal data preparation (forward-fill + train-only medians, continuous time_idx)
.venv/bin/python src/02_prepare_data.py

# 3. Benchmark baselines (Naive Persistence & Per-Route Log-Return Multi-Output Ridge)
.venv/bin/python src/03_baselines.py

# 4. Train TFT model and save best checkpoint + dataset parameters
.venv/bin/python src/04_train_tft.py

# 5. Evaluate on untouched test set, compute variable importance & generate plots
.venv/bin/python src/05_evaluate.py
```

### 3. Run the Live 7-Day Voyage Decision Engine

```bash
# Default Capesize (C10_182) chartering decision report
.venv/bin/python src/06_predict_voyage.py --route C10_182

# Default Panamax (P3A82) report
.venv/bin/python src/06_predict_voyage.py --route P3A82

# Custom voyage parameters
.venv/bin/python src/06_predict_voyage.py --route C10_182 --cargo_mt 175000 --distance_nm 4600 --speed_knots 12.5 --port_days 4.5 --fuel_mt_per_day 46
```

---

## Latest Test Results & Output Explanations

### Untouched Test Set Comparison (40 Rolling Windows: 20 `C10_182`, 20 `P3A82`)

| Model | Route | MAE (USD/day) | RMSE (USD/day) | MAPE (%) | R² | DirAcc (%) | PI80 Coverage (%) | Mean Interval Width (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Naive_Persistence` | `ALL` | 3,619.46 | 5,891.55 | 9.70 | 0.8080 | 0.00 | — | — |
| `Ridge_Regression` | `ALL` | 4,584.13 | 8,140.61 | 11.53 | 0.6335 | 53.21 | — | — |
| **`TFT_Median`** | **`ALL`** | **3,533.88** | **5,847.12** | **9.30** | **0.8109** | **66.79** | **82.14** | **11,089.80** |
| `Naive_Persistence` | `C10_182` | 6,426.81 | 8,272.51 | 14.62 | -1.0865 | 0.00 | — | — |
| `Ridge_Regression` | `C10_182` | 8,356.77 | 11,459.11 | 18.38 | -3.0035 | 41.43 | — | — |
| **`TFT_Median`** | **`C10_182`** | **6,386.77** | **8,227.36** | **14.58** | **-1.0638** | **58.57** | **75.00** | **19,622.54** |
| `Naive_Persistence` | `P3A82` | 812.11 | 993.12 | 4.79 | -0.0495 | 0.00 | — | — |
| `Ridge_Regression` | `P3A82` | 811.49 | 1,108.15 | 4.68 | -0.3067 | 65.00 | — | — |
| **`TFT_Median`** | **`P3A82`** | **680.99** | **829.48** | **4.03** | **0.2678** | **75.00** | **89.29** | **2,557.06** |

### Understanding the Outputs

- **`outputs/final_test_metrics.csv`**: Aggregate test comparison across `ALL`, `C10_182`, and `P3A82`. `TFT_Median` (`q50`) outperforms both `Naive_Persistence` and `Ridge_Regression` on every aggregate metric (`MAE`, `RMSE`, `MAPE_pct`, `R2`, and `DirAcc_pct`), with **82.14%** overall empirical 80% prediction interval coverage (close to the 80% nominal target).
- **`outputs/test_metrics_by_horizon.csv`**: Day-by-day error profile from `Day 1` to `Day 7`. Error grows smoothly with horizon—on `C10_182` from MAE `2,330.55` (MAPE `5.68%`, `60.0%` PI80 coverage) on Day 1 to `9,965.72` (MAPE `22.21%`, `85.0%` coverage) on Day 7; on `P3A82` from MAE `244.49` (MAPE `1.52%`, `75.0%` coverage) on Day 1 to `1,041.13` (MAPE `6.00%`, `100.0%` coverage) on Day 7.
- **`outputs/tft_test_predictions.csv`**: Row-level test forecasts (`Route`, `origin_date`, `target_date`, `horizon_day`, `actual_rate`, `pred_q10`, `pred_q50`, `pred_q90`, `persistence_pred`) across all 40 test windows (280 horizon-day rows).
- **`outputs/tft_feature_importance.csv`**: Sum-reduced TFT Variable Selection weights across encoder, decoder, and static groups. Among market drivers in the encoder, the top contributors are `Newcastle_Coal_Price_USD` (`10.16%`), `VLSFO_Singapore` (`7.31%`), and `Iron_Ore_62Fe_USD_dmt` (`7.09%`), alongside `Bid_Ask_Spread` (`5.88%`), `log_return` (`5.69%`), and `BDI` (`4.51%`).
- **Diagnostic Charts**:
  - `outputs/test_forecast_actual_vs_pred.png`: Actual vs. TFT `q50` + 80% PI (`q10`–`q90`) vs. Naive Persistence for Day 1 and Day 7 across both routes.
  - `outputs/tft_variable_importance.png`: Normalized encoder and static variable importance bar charts.
  - `outputs/horizon_error_profile.png`: MAE and MAPE progression across forecast horizons `Day 1`–`Day 7`.
- **Voyage Decision Report (`src/06_predict_voyage.py`)**: Prints a 7-day forward hire curve (`q10`, `q50`, `q90`), side-by-side voyage economics (**Scenario A: Fix Now** at Day 1 vs. **Scenario B: Delayed** at Days 5–7 average, including VLSFO bunker cost and delivered `$/MT`), and an uncertainty-aware timing signal (`FIX NOW`, `FIX NOW (HIGH VOLATILITY — HEDGE / PARTIAL COVER)`, `WAIT / DEFER FIXTURE`, `MONITOR CLOSELY (HIGH UNCERTAINTY)`, or `NEUTRAL / FLEXIBLE`).

---

## Key Artifacts

- **Source Scripts (`src/`)**:
  - `src/01_audit.py` — Raw dataset audit
  - `src/02_prepare_data.py` — Leak-free preprocessing & temporal split generation
  - `src/03_baselines.py` — Naive Persistence & Ridge Regression baselines
  - `src/04_train_tft.py` — TFT model training & validation verification
  - `src/05_evaluate.py` — Untouched test evaluation, feature importance & plots
  - `src/06_predict_voyage.py` — Live 7-day forward forecast & chartering decision engine
- **Data (`data/`)**:
  - `data/freight_dataset.csv` — Read-only raw dataset
  - `data/clean_tft_dataset.parquet` — Cleaned, leak-free dataset (334 rows × 22 cols)
- **Model & Evaluation Outputs (`outputs/`)**:
  - `outputs/checkpoints/best_tft.ckpt` & `outputs/tft_artifacts.pt` — Frozen best TFT checkpoint (epoch 49, `val_loss=0.023389`) and dataset parameters
  - `outputs/baseline_metrics.csv` — Validation & test metrics for Naive Persistence and Ridge baselines
  - `outputs/final_test_metrics.csv` — Final test comparison table
  - `outputs/test_metrics_by_horizon.csv` — Day 1–7 horizon error breakdown
  - `outputs/tft_test_predictions.csv` — Per-window, per-horizon quantile predictions
  - `outputs/tft_feature_importance.csv` — TFT encoder, decoder & static variable weights
  - `outputs/test_forecast_actual_vs_pred.png`, `outputs/tft_variable_importance.png`, `outputs/horizon_error_profile.png` — Evaluation figures
