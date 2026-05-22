"""
One command: build simple predicted-price workbook (2021-2024) and open it.

  python scripts/open_excel_comparison.py

Opens: artifacts/Excel_vs_Model_Comparison.xlsx
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from _bootstrap import bootstrap_src_on_path

bootstrap_src_on_path()

from commodity_pricing.compare_excel_model import run_excel_vs_model_comparison  # noqa: E402
from commodity_pricing.paths import load_config, project_root  # noqa: E402


def open_in_excel(path: Path) -> None:
    path = path.resolve()
    if sys.platform == "win32":
        os.startfile(str(path))  # noqa: S606 — opens with default app (Excel)
    elif sys.platform == "darwin":
        subprocess.run(["open", str(path)], check=False)
    else:
        subprocess.run(["xdg-open", str(path)], check=False)


def main() -> None:
    cfg = load_config()
    root = project_root()
    xlsx = root / "artifacts" / "Excel_vs_Model_Comparison.xlsx"

    print("Building predicted prices for last 4 years (2021-2024)...")
    run_excel_vs_model_comparison(
        root,
        cfg["crops"],
        variant="global",
        use_imputed=True,
        compare_years=(2021, 2024),
        train_end_year=2020,
    )

    if not xlsx.is_file():
        print(f"Error: file not created: {xlsx}")
        sys.exit(1)

    print(f"\nOpening: {xlsx}")
    print("  Sheets: Summary, Predictions_2021_2024")
    open_in_excel(xlsx)


if __name__ == "__main__":
    main()
