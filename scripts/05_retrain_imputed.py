"""
Retrain full pipeline on imputed monthly data (filled gaps, especially Cotton).

Steps:
  1. Ensure tn_monthly_agg_imputed.csv
  2. Split + features (*_imputed.csv)
  3. Backtest v2 -> artifacts/metrics/*_imputed.csv
  4. Future forecast 2025-2028 -> artifacts/forecasts/*_imputed*
"""
from __future__ import annotations

from pathlib import Path

from _bootstrap import bootstrap_src_on_path

bootstrap_src_on_path()

import pandas as pd

from commodity_pricing.data_qa import impute_missing_months  # noqa: E402
from commodity_pricing.forecast_future import (  # noqa: E402
    future_month_stamps,
    load_best_models,
    run_future_forecast,
)
from commodity_pricing.paths import load_config, project_root  # noqa: E402
from commodity_pricing.pipeline_prepare import prepare_monthly_pipeline  # noqa: E402
from commodity_pricing.train_eval_improved import run_improved_backtest  # noqa: E402


def _ensure_imputed(proc: Path, cfg: dict) -> pd.DataFrame:
    imputed_path = proc / "tn_monthly_agg_imputed.csv"
    raw_path = proc / "tn_monthly_agg.csv"
    if not raw_path.is_file():
        raise FileNotFoundError(f"Run Phase 1 first. Missing {raw_path}")

    if not imputed_path.is_file():
        raw = pd.read_csv(raw_path, parse_dates=["date"])
        imputed = impute_missing_months(
            raw,
            cfg["crops"],
            start=cfg["split"]["train_start"],
            end=cfg["split"]["test_end"],
        )
        imputed.to_csv(imputed_path, index=False)
        print(f"Created {imputed_path}")

    df = pd.read_csv(imputed_path, parse_dates=["date"])
    n_imputed = int(df.get("imputed", pd.Series([False] * len(df))).sum())
    print(f"Loaded imputed monthly: {len(df)} rows ({n_imputed} imputed cells)")
    return df


def main() -> None:
    cfg = load_config()
    root = project_root()
    proc = root / cfg["data"]["processed_dir"]
    split_cfg = cfg["split"]
    crops: list[str] = cfg["crops"]

    monthly = _ensure_imputed(proc, cfg)
    # modeling columns
    monthly_model = monthly[["date", "crop", "price"]].copy()
    monthly_model["source"] = monthly.get("source", "tn_wholesale_agg_imputed")
    monthly_model["market"] = "TN_mean"
    monthly_model["price_unit"] = "Rs_per_quintal"

    print("\n>>> Split + features (imputed)")
    paths = prepare_monthly_pipeline(
        monthly_model,
        proc,
        train_end=split_cfg["train_end"],
        test_start=split_cfg["test_start"],
        test_end=split_cfg["test_end"],
        suffix="imputed",
    )
    for p in paths.values():
        print(f"  {p}")

    train_feat = pd.read_csv(proc / "tn_features_train_imputed.csv", parse_dates=["date"])
    test_feat = pd.read_csv(proc / "tn_features_test_imputed.csv", parse_dates=["date"])
    train_monthly = pd.read_csv(proc / "tn_train_imputed.csv", parse_dates=["date"])
    test_monthly = pd.read_csv(proc / "tn_test_imputed.csv", parse_dates=["date"])

    print("\n>>> Backtest v2 (imputed)")
    metrics_dir = root / "artifacts" / "metrics"
    summary, best, _pred = run_improved_backtest(
        crops=crops,
        train_feat=train_feat,
        test_feat=test_feat,
        train_monthly=train_monthly,
        test_monthly=test_monthly,
        artifacts_root=root / "artifacts",
        ml_models=cfg["models"]["ml"],
        file_tag="imputed",
    )
    print(best.to_string(index=False))

    print("\n>>> Future forecast (imputed, full history)")
    fc_cfg = cfg.get("forecast", {})
    hist = monthly_model[monthly_model["date"] <= split_cfg["test_end"]].copy()
    model_pick = metrics_dir / "best_model_per_crop_imputed.csv"
    best_models = load_best_models(model_pick, crops)
    future_dates = future_month_stamps(
        fc_cfg.get("start", "2025-01-01"),
        fc_cfg.get("end", "2028-12-01"),
    )

    fc_root = root / "artifacts" / "forecasts"
    all_fc = run_future_forecast(
        hist,
        crops,
        best_models,
        future_dates,
        root / "artifacts",
        file_tag="imputed",
    )

    print(f"\nWrote {fc_root / 'future_prices_all_crops_imputed.csv'}")
    print("\nDone. Compare backtest_summary.csv vs backtest_summary_imputed.csv")


if __name__ == "__main__":
    main()
