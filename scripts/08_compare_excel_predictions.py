"""
Compare Excel (TN) actual prices vs model predictions for recent years.

The model was trained on 2011-2020. This script compares month-by-month:
  - actual_excel  -> from Crop List TN.xlsx (parsed)
  - model_predicted -> backtest on 2021-2024 (unseen during training)

Outputs: artifacts/comparison/{variant}/
  - excel_vs_model_comparison.xlsx  <- open in Excel
  - excel_vs_model_monthly.csv
  - compare_{Crop}.png
"""
from __future__ import annotations

import argparse
import webbrowser

from _bootstrap import bootstrap_src_on_path

bootstrap_src_on_path()

from commodity_pricing.compare_excel_model import run_excel_vs_model_comparison  # noqa: E402
from commodity_pricing.paths import load_config, project_root  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Excel actuals vs model predictions")
    parser.add_argument("--variant", default="global", choices=("global", "imputed", "raw"))
    parser.add_argument("--years", default="2021-2024", help="Year range e.g. 2021-2024")
    parser.add_argument("--raw-excel", action="store_true", help="Use non-imputed TN monthly data")
    parser.add_argument("--open", action="store_true", help="Open Excel output")
    args = parser.parse_args()

    y0, y1 = (int(x) for x in args.years.split("-"))
    cfg = load_config()
    root = project_root()

    xlsx = run_excel_vs_model_comparison(
        root,
        cfg["crops"],
        variant=args.variant,
        use_imputed=not args.raw_excel,
        compare_years=(y0, y1),
        train_end_year=2020,
    )

    print("\nExcel vs model comparison ready:")
    print(f"  {xlsx}")
    print(f"  {xlsx.parent / 'excel_vs_model_monthly.csv'}")
    print(f"  Charts: {xlsx.parent / 'compare_Rice.png'} (etc.)")
    print("\nIn Excel: see Summary sheet, then Rice/Wheat/... sheets for each month.")

    if args.open:
        webbrowser.open(xlsx.as_uri())


if __name__ == "__main__":
    main()
