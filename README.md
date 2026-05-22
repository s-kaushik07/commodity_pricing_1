# Commodity Price Forecasting (TN — 5 crops)

Forecast wholesale crop prices for **Rice, Wheat, Maize, Cotton, and Gram** using Tamil Nadu data, with a time-based backtest then future forecasts.

## Data

Place Excel files in `raw_data/`:

- `Crop List TN.xlsx`
- `Rough India and Global Level Crop Data.xlsx`

**Phase 0 scope:** TN workbook first (`2011–2024` for all five crops).

## Project layout

```text
commodity_pricing_1/
  config/project.yaml      # crops, train/test years, paths
  raw_data/                # uploaded Excel (do not edit manually in scripts)
  data/processed/          # cleaned CSVs (Phase 1+)
  scripts/                 # pipeline scripts (Phase 1+)
  notebooks/               # optional exploration
  artifacts/
    models/                # trained models
    metrics/               # backtest scores
    forecasts/             # prediction CSVs
```

## Setup (Windows / PowerShell)

```powershell
cd c:\Users\Kaushik\.vscode\commodity_pricing_1
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Modeling plan

| Step | Description |
|------|-------------|
| Preprocess | Wide Excel → monthly `date, crop, price` |
| Split | Train **2011–2020**, test **2021–2024** (by date) |
| Models | SARIMA + XGBoost / LightGBM / Random Forest |
| Evaluate | MAE, RMSE, MAPE on test years |
| Deploy | Retrain on full history → forecast beyond 2024 |

See `config/project.yaml` for exact dates and crop list.

## Pipeline scripts

| Script | Purpose |
|--------|---------|
| `scripts/01_load_clean.py` | Load TN Excel → processed CSV |
| `scripts/02_split.py` | Time-based train/test split |
| `scripts/02_eda.py` | Trend plots & summary |
| `scripts/03_features.py` | Lags & calendar features |
| `scripts/02_run_prepare.py` | Run split + EDA + features |
| `scripts/03_train_eval.py` | Train & backtest 2021–2024 |
| `scripts/04_forecast_future.py` | Forecast after backtest |

### Phase 1 outputs (`data/processed/`)

| File | Description |
|------|-------------|
| `tn_monthly_prices.csv` | Market-level wholesale prices |
| `tn_monthly_agg.csv` | **Monthly mean per crop** (use for modeling) |
| `tn_seasonal_prices.csv` | Seasonwise averages (Kharif/Rabi/Summer) |
| `data_quality_report.txt` | Row counts per crop, train/test coverage |

Run pipeline:

```powershell
.\.venv\Scripts\Activate.ps1
python scripts\01_load_clean.py
python scripts\02_run_prepare.py   # split + EDA + features
```

### Phase 2–3 outputs

| File | Description |
|------|-------------|
| `tn_train.csv` / `tn_test.csv` | Monthly prices by split |
| `tn_features_train.csv` / `tn_features_test.csv` | Model-ready features |
| `artifacts/eda/*.png` | Trend & seasonality charts |

## Status

- [x] Phase 0 — structure, config, environment
- [x] Phase 1 — load & clean (TN monthly + seasonal)
- [x] Phase 2 — time split + trend EDA
- [x] Phase 3 — feature engineering
- [x] Phase 4 — train & backtest (2021–2024)
- [x] Phase 5 — future forecast (2025–2028)
- [x] Imputed retrain + global features pipeline

Run Phase 4:

```powershell
python scripts\03_train_eval.py
```

Run Phase 5:

```powershell
python scripts\04_forecast_future.py
```

Retrain on imputed data (filled missing months):

```powershell
python scripts\05_retrain_imputed.py
```

Merge global Excel + retrain (imputed TN + India/global features):

```powershell
python scripts\06_global_retrain.py
```

**Review 4-year forecast** (HTML report + dashboards):

```powershell
python scripts\07_review_predictions.py --variant global --open
```

**Compare Excel actuals vs model** — generates Excel and opens it:

```powershell
python scripts\open_excel_comparison.py
```

Or double-click `open_comparison.bat`. File: `artifacts/Excel_vs_Model_Comparison.xlsx` (Summary sheet first).

Phase 5 outputs: `artifacts/forecasts/future_prices_all_crops.csv`, per-crop CSVs, plots in `artifacts/forecasts/plots/`.

Backtest outputs: `artifacts/metrics/backtest_summary.csv`, `best_model_per_crop.csv`, plots in `artifacts/metrics/plots/`.
- [ ] Phase 4–7 — models, metrics, future forecast
