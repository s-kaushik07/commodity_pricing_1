"""
Phase 5: Retrain on full history (2011-2024) and forecast future months.

Uses best model per crop from backtest v2 (fallback: naive_last).

Outputs:
  artifacts/forecasts/future_prices_all_crops.csv
  artifacts/forecasts/forecast_{crop}_2025_2028.csv
  artifacts/forecasts/models_used.csv
  artifacts/forecasts/plots/forecast_{crop}.png
"""
from __future__ import annotations

from pathlib import Path

from _bootstrap import bootstrap_src_on_path

bootstrap_src_on_path()

import pandas as pd

from commodity_pricing.forecast_future import (  # noqa: E402
    future_month_stamps,
    load_best_models,
    run_future_forecast,
)
from commodity_pricing.paths import load_config, project_root  # noqa: E402


def main() -> None:
    cfg = load_config()
    root = project_root()
    proc = root / cfg["data"]["processed_dir"]
    fc_cfg = cfg.get("forecast", {})

    monthly_path = proc / "tn_monthly_agg.csv"
    monthly = pd.read_csv(monthly_path, parse_dates=["date"])

    hist_end = pd.Timestamp(cfg["split"]["test_end"])
    monthly = monthly[monthly["date"] <= hist_end].copy()

    model_pick = root / fc_cfg.get(
        "model_pick", "artifacts/metrics/best_model_per_crop_v2.csv"
    )
    if not model_pick.is_file():
        model_pick = root / "artifacts/metrics/best_model_per_crop.csv"

    crops: list[str] = cfg["crops"]
    best = load_best_models(model_pick, crops)

    start = fc_cfg.get("start", "2025-01-01")
    end = fc_cfg.get("end", "2028-12-01")
    future_dates = future_month_stamps(start, end)

    print("Phase 5 — future forecast")
    print(f"  History through: {hist_end.date()}")
    print(f"  Forecast: {start} to {end} ({len(future_dates)} months)")
    print("  Models per crop:")
    for c in crops:
        print(f"    {c}: {best[c]}")

    all_fc = run_future_forecast(
        monthly,
        crops,
        best,
        future_dates,
        root / "artifacts",
    )

    out = root / "artifacts" / "forecasts" / "future_prices_all_crops.csv"
    print(f"\nWrote {out} ({len(all_fc)} rows)")
    print(all_fc.groupby("crop")["predicted_price"].agg(["min", "max", "mean"]).round(2))


if __name__ == "__main__":
    main()
