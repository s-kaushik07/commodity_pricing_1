"""
Repair forecast artifacts by writing explicit Rs/kg output files.

This script reads forecast CSVs under artifacts/forecasts and writes corresponding
*_rs_per_kg.csv files with explicit predicted price columns in both
Rs per quintal and Rs per kg.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from _bootstrap import bootstrap_src_on_path
bootstrap_src_on_path()
from commodity_pricing.paths import project_root  # noqa: E402


def _convert_rs_per_kg(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "predicted_price" in out.columns:
        out["predicted_price_Rs_per_quintal"] = out["predicted_price"].astype(float)
        out["predicted_price_Rs_per_kg"] = out["predicted_price_Rs_per_quintal"] / 100.0
    elif "price" in out.columns:
        out["price_Rs_per_quintal"] = out["price"].astype(float)
        out["price_Rs_per_kg"] = out["price_Rs_per_quintal"] / 100.0
    else:
        raise ValueError("No price column found to convert to Rs per kg")
    return out


def _write_rs_per_kg(source: Path, target: Path) -> None:
    df = pd.read_csv(source, parse_dates=["date"])
    out = _convert_rs_per_kg(df)
    out.to_csv(target, index=False)
    print(f"Wrote corrected Rs/kg file: {target}")


def main() -> None:
    root = project_root()
    forecasts_dir = root / "artifacts" / "forecasts"

    base_targets = [
        ("future_prices_all_crops.csv", "future_prices_all_crops_rs_per_kg.csv"),
        ("future_prices_all_crops_imputed.csv", "future_prices_all_crops_imputed_rs_per_kg.csv"),
        ("future_prices_all_crops_global.csv", "future_prices_all_crops_global_rs_per_kg.csv"),
        ("future_prices_all_crops_retail.csv", "future_prices_all_crops_retail_rs_per_kg.csv"),
        ("future_prices_all_crops_retail_ml.csv", "future_prices_all_crops_retail_ml_rs_per_kg.csv"),
        ("future_prices_all_crops_retail_walk.csv", "future_prices_all_crops_retail_walkforward_rs_per_kg.csv"),
    ]

    for source_name, target_name in base_targets:
        source = forecasts_dir / source_name
        target = forecasts_dir / target_name
        if not source.exists():
            print(f"Skipping missing source file: {source_name}")
            continue
        _write_rs_per_kg(source, target)

    # Also fix individual crop forecast files for Rs/kg outputs.
    for source in sorted(forecasts_dir.glob("forecast_*_2025_2028*.csv")):
        if source.name.endswith("_rs_per_kg.csv"):
            continue
        target = source.with_name(source.stem + "_rs_per_kg.csv")
        _write_rs_per_kg(source, target)

    print("Done.")


if __name__ == "__main__":
    main()
