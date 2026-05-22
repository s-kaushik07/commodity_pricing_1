"""
Phase 1: Load Tamil Nadu crop Excel sheets and write cleaned CSVs.

Outputs:
  data/processed/tn_monthly_prices.csv      (market-level)
  data/processed/tn_monthly_agg.csv         (monthly mean per crop — use for modeling)
  data/processed/tn_seasonal_prices.csv     (seasonwise averages)
  data/processed/data_quality_report.txt
"""
from __future__ import annotations

from pathlib import Path

from _bootstrap import bootstrap_src_on_path

bootstrap_src_on_path()

from commodity_pricing.load_tn import (  # noqa: E402
    build_tn_monthly_prices,
    write_quality_report,
)
from commodity_pricing.paths import load_config, project_root  # noqa: E402


def main() -> None:
    cfg = load_config()
    root = project_root()
    raw_dir = root / cfg["data"]["raw_dir"]
    out_dir = root / cfg["data"]["processed_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    workbook = raw_dir / cfg["data"]["tn_workbook"]
    if not workbook.is_file():
        raise FileNotFoundError(f"Missing workbook: {workbook}")

    crops: dict[str, str] = cfg["tn_crop_sheets"]
    market_df, agg_df, seasonal_df = build_tn_monthly_prices(workbook, crops)

    paths = {
        "tn_monthly_prices.csv": market_df,
        "tn_monthly_agg.csv": agg_df,
        "tn_seasonal_prices.csv": seasonal_df,
    }
    for name, frame in paths.items():
        dest = out_dir / name
        frame.to_csv(dest, index=False)
        print(f"Wrote {dest} ({len(frame)} rows)")

    report_path = out_dir / "data_quality_report.txt"
    write_quality_report(
        agg_df,
        report_path,
        train_end=cfg["split"]["train_end"],
        test_end=cfg["split"]["test_end"],
    )
    print(f"Wrote {report_path}")
    print("\nDone. Use tn_monthly_agg.csv for Phase 2+ modeling.")


if __name__ == "__main__":
    main()
