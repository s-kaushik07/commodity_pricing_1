"""
Generate a professional forecast review package (HTML report + charts + tables).

Outputs under artifacts/review/{variant}/:
  - forecast_review_report.html   <- open in browser (main deliverable)
  - forecast_review_summary.csv
  - forecast_annual_means.csv
  - dashboard_all_crops.png
  - review_{Crop}.png  (3-panel per crop)
  - annual_forecast_by_year.png
  - crop_forecast_comparison.png

Usage:
  python scripts/07_review_predictions.py
  python scripts/07_review_predictions.py --variant global
  python scripts/07_review_predictions.py --variant imputed
  python scripts/07_review_predictions.py --all
"""
from __future__ import annotations

import argparse
import webbrowser

from _bootstrap import bootstrap_src_on_path

bootstrap_src_on_path()

from commodity_pricing.paths import load_config, project_root  # noqa: E402
from commodity_pricing.review_predictions import run_forecast_review  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Build forecast review report")
    parser.add_argument(
        "--variant",
        choices=("global", "imputed", "raw"),
        default="global",
        help="Which forecast run to review (default: global)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Generate reports for global, imputed, and raw",
    )
    parser.add_argument("--open", action="store_true", help="Open HTML report in browser")
    args = parser.parse_args()

    cfg = load_config()
    root = project_root()
    crops: list[str] = cfg["crops"]
    variants = ["global", "imputed", "raw"] if args.all else [args.variant]

    for v in variants:
        print(f"\n>>> Building review package: {v}")
        html_path = run_forecast_review(root, crops, variant=v)
        print(f"  HTML report: {html_path}")
        print(f"  Folder: {html_path.parent}")
        if args.open and v == variants[-1]:
            webbrowser.open(html_path.as_uri())

    print("\nDone. Share forecast_review_report.html in your project demo or report.")


if __name__ == "__main__":
    main()
