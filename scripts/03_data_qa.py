"""
Data QA: missing months, duplicates, large month-over-month moves.
Optional imputed monthly file for Cotton gaps.

Outputs:
  artifacts/qa/data_issues.csv
  artifacts/qa/crop_summary.csv
  artifacts/qa/qa_report.md
  data/processed/tn_monthly_agg_imputed.csv  (optional fill gaps)
"""
from __future__ import annotations

from _bootstrap import bootstrap_src_on_path

bootstrap_src_on_path()

import pandas as pd

from commodity_pricing.data_qa import impute_missing_months, qa_monthly_prices  # noqa: E402
from commodity_pricing.paths import load_config, project_root  # noqa: E402


def main() -> None:
    cfg = load_config()
    root = project_root()
    proc = root / cfg["data"]["processed_dir"]
    qa_dir = root / "artifacts" / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)

    src = proc / "tn_monthly_agg.csv"
    df = pd.read_csv(src, parse_dates=["date"])
    crops: list[str] = cfg["crops"]

    issues, summary, report = qa_monthly_prices(
        df,
        crops,
        start=cfg["split"]["train_start"],
        end=cfg["split"]["test_end"],
    )

    issues.to_csv(qa_dir / "data_issues.csv", index=False)
    summary.to_csv(qa_dir / "crop_summary.csv", index=False)
    (qa_dir / "qa_report.md").write_text(report, encoding="utf-8")

    imputed = impute_missing_months(
        df,
        crops,
        start=cfg["split"]["train_start"],
        end=cfg["split"]["test_end"],
    )
    imputed.to_csv(proc / "tn_monthly_agg_imputed.csv", index=False)

    print(f"Wrote {qa_dir / 'qa_report.md'}")
    print(f"Wrote {qa_dir / 'data_issues.csv'} ({len(issues)} flagged rows)")
    print(f"Wrote {proc / 'tn_monthly_agg_imputed.csv'} ({len(imputed)} rows)")
    print("\n--- Crop summary ---")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
