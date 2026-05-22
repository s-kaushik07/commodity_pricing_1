"""
Phase 2b: Trend analysis (EDA) on split monthly data.

Outputs under artifacts/eda/
"""
from __future__ import annotations

from pathlib import Path

from _bootstrap import bootstrap_src_on_path

bootstrap_src_on_path()

from commodity_pricing.eda import run_trend_eda  # noqa: E402
from commodity_pricing.paths import load_config, project_root  # noqa: E402


def main() -> None:
    cfg = load_config()
    root = project_root()
    proc = root / cfg["data"]["processed_dir"]
    src = proc / "tn_monthly_split.csv"
    if not src.is_file():
        raise FileNotFoundError(f"Run scripts/02_split.py first. Missing: {src}")

    import pandas as pd

    df = pd.read_csv(src, parse_dates=["date"])
    out_dir = root / "artifacts" / "eda"
    summary_path = run_trend_eda(df, out_dir)
    print(f"Wrote plots to {out_dir}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
