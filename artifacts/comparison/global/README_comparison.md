# Excel vs model comparison

## What is compared
- **actual_excel**: monthly price from `Crop List TN.xlsx` (parsed into CSV)
- **model_predicted**: forecast on each month using only data up to prior months; model trained on **2011–2020** only
- **Period compared**: 2021–2024 (model did NOT train on these years)

## Files
- `excel_vs_model_comparison.xlsx` — simple workbook: Summary + Predictions_2021_2024
- `excel_vs_model_monthly.csv` — full month-by-month table
- `compare_*.png` — charts

## Columns
| Column | Meaning |
|--------|---------|
| actual_excel | Price from your uploaded TN Excel |
| model_predicted | Price predicted by the best backtest model |
| difference | model_predicted − actual_excel |
| pct_error | absolute % error |

Variant: global
