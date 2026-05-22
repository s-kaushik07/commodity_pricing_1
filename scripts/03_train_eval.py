"""
Phase 4: Train models and backtest on 2021–2024 (time-based test set).

Models per crop:
  - Baselines: naive_last, seasonal_naive
  - SARIMA (auto_arima, monthly)
  - XGBoost, LightGBM, Random Forest (feature table)

Outputs:
  artifacts/models/*.joblib
  artifacts/metrics/backtest_summary.csv
  artifacts/metrics/best_model_per_crop.csv
  artifacts/metrics/backtest_predictions.csv
  artifacts/metrics/plots/backtest_*.png
"""
from __future__ import annotations

from _bootstrap import bootstrap_src_on_path

bootstrap_src_on_path()

import pandas as pd

from commodity_pricing.paths import load_config, project_root  # noqa: E402
from commodity_pricing.train_eval import run_backtest  # noqa: E402


def main() -> None:
    cfg = load_config()
    root = project_root()
    proc = root / cfg["data"]["processed_dir"]
    crops: list[str] = cfg["crops"]

    train_feat = pd.read_csv(proc / "tn_features_train.csv", parse_dates=["date"])
    test_feat = pd.read_csv(proc / "tn_features_test.csv", parse_dates=["date"])
    train_monthly = pd.read_csv(proc / "tn_train.csv", parse_dates=["date"])
    test_monthly = pd.read_csv(proc / "tn_test.csv", parse_dates=["date"])

    summary, best = run_backtest(
        crops=crops,
        train_feat=train_feat,
        test_feat=test_feat,
        train_monthly=train_monthly,
        test_monthly=test_monthly,
        artifacts_root=root / "artifacts",
        ml_models=cfg["models"]["ml"],
    )

    print("\n=== Backtest metrics (2021-2024) ===")
    print(summary.to_string(index=False))
    print("\n=== Best model per crop (by MAE) ===")
    print(best.to_string(index=False))
    print(f"\nSaved under {root / 'artifacts' / 'metrics'}")


if __name__ == "__main__":
    main()
