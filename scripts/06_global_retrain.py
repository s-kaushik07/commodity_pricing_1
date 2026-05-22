"""
Merge India/global Excel prices into imputed TN features, retrain, and forecast.

Uses: raw_data/Rough India and Global Level Crop Data.xlsx

Outputs:
  data/processed/global_monthly_prices.csv
  data/processed/tn_features_*_global.csv
  artifacts/metrics/backtest_summary_global.csv
  artifacts/forecasts/future_prices_all_crops_global.csv
"""
from __future__ import annotations

from pathlib import Path

from _bootstrap import bootstrap_src_on_path

bootstrap_src_on_path()

import pandas as pd

from commodity_pricing.features import ml_feature_columns  # noqa: E402
from commodity_pricing.forecast_future import (  # noqa: E402
    future_month_stamps,
    load_best_models,
    run_future_forecast,
)
from commodity_pricing.load_global import (  # noqa: E402
    build_global_monthly_prices,
    merge_global_into_features,
)
from commodity_pricing.paths import load_config, project_root  # noqa: E402
from commodity_pricing.train_eval_improved import run_improved_backtest  # noqa: E402


def main() -> None:
    cfg = load_config()
    root = project_root()
    proc = root / cfg["data"]["processed_dir"]
    raw = root / cfg["data"]["raw_dir"]
    global_wb = raw / cfg["data"]["global_workbook"]
    crops: list[str] = cfg["crops"]
    split_cfg = cfg["split"]

    print(">>> Build global monthly reference prices")
    global_prices = build_global_monthly_prices(global_wb)
    global_prices.to_csv(proc / "global_monthly_prices.csv", index=False)
    print(f"  {proc / 'global_monthly_prices.csv'} ({len(global_prices)} rows)")

    feat_cols = ml_feature_columns(include_global=True)

    for split_name in ("train", "test", ""):
        if split_name:
            src = proc / f"tn_features_{split_name}_imputed.csv"
            out = proc / f"tn_features_{split_name}_global.csv"
        else:
            src = proc / "tn_features_imputed.csv"
            out = proc / "tn_features_global.csv"
        if not src.is_file():
            raise FileNotFoundError(f"Run 05_retrain_imputed.py first. Missing {src}")
        feat = pd.read_csv(src, parse_dates=["date"])
        merged = merge_global_into_features(feat, global_prices)
        merged.to_csv(out, index=False)
        print(f"  Wrote {out} ({len(merged)} rows)")

    train_feat = pd.read_csv(proc / "tn_features_train_global.csv", parse_dates=["date"])
    test_feat = pd.read_csv(proc / "tn_features_test_global.csv", parse_dates=["date"])
    train_monthly = pd.read_csv(proc / "tn_train_imputed.csv", parse_dates=["date"])
    test_monthly = pd.read_csv(proc / "tn_test_imputed.csv", parse_dates=["date"])

    print("\n>>> Backtest with global features (imputed TN)")
    summary, best, _ = run_improved_backtest(
        crops=crops,
        train_feat=train_feat,
        test_feat=test_feat,
        train_monthly=train_monthly,
        test_monthly=test_monthly,
        artifacts_root=root / "artifacts",
        ml_models=cfg["models"]["ml"],
        file_tag="global",
        feat_cols=feat_cols,
    )
    print("\n=== Best model per crop (global features) ===")
    print(best.to_string(index=False))

    print("\n>>> Future forecast (global features)")
    imputed_path = proc / "tn_monthly_agg_imputed.csv"
    monthly = pd.read_csv(imputed_path, parse_dates=["date"])
    monthly = monthly[monthly["date"] <= split_cfg["test_end"]][["date", "crop", "price"]]

    fc_cfg = cfg.get("forecast", {})
    future_dates = future_month_stamps(
        fc_cfg.get("start", "2025-01-01"),
        fc_cfg.get("end", "2028-12-01"),
    )
    model_pick = root / "artifacts" / "metrics" / "best_model_per_crop_global.csv"
    best_models = load_best_models(model_pick, crops)

    run_future_forecast(
        monthly,
        crops,
        best_models,
        future_dates,
        root / "artifacts",
        file_tag="global",
        global_prices=global_prices,
        feat_cols=feat_cols,
    )
    print(f"\nDone. Compare backtest_summary_imputed.csv vs backtest_summary_global.csv")


if __name__ == "__main__":
    main()
