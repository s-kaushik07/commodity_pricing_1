from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _df_to_md(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown()
    except ImportError:
        return df.to_string()


def expected_month_range(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(start=start, end=end, freq="MS")


def qa_monthly_prices(
    df: pd.DataFrame,
    crops: list[str],
    *,
    start: str = "2011-01-01",
    end: str = "2024-12-01",
    outlier_pct_threshold: float = 40.0,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    Run QA checks on tn_monthly_agg-style data.
    Returns (issues_detail, per_crop_summary, markdown_report).
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    expected = expected_month_range(start, end)

    issues: list[dict] = []
    summaries: list[dict] = []

    for crop in crops:
        sub = df[df["crop"] == crop].sort_values("date")
        dates = sub["date"]
        dupes = dates[dates.duplicated()].tolist()
        if dupes:
            for d in dupes:
                issues.append(
                    {"crop": crop, "issue": "duplicate_date", "date": d, "detail": "duplicate row"}
                )

        present = pd.DatetimeIndex(dates.unique())
        missing = expected.difference(present)
        for d in missing:
            issues.append(
                {
                    "crop": crop,
                    "issue": "missing_month",
                    "date": d,
                    "detail": "no price row in range",
                }
            )

        sub = sub.set_index("date")
        pct = sub["price"].pct_change() * 100.0
        for d, p in pct.items():
            if pd.isna(p):
                continue
            if abs(p) >= outlier_pct_threshold:
                issues.append(
                    {
                        "crop": crop,
                        "issue": "large_mom_change",
                        "date": d,
                        "detail": f"{p:.1f}% month-over-month",
                    }
                )

        neg = sub[sub["price"] <= 0]
        for d in neg.index:
            issues.append(
                {"crop": crop, "issue": "non_positive_price", "date": d, "detail": sub.loc[d, "price"]}
            )

        mom_flags = sum(1 for x in issues if x["crop"] == crop and x["issue"] == "large_mom_change")

        summaries.append(
            {
                "crop": crop,
                "rows": len(sub),
                "expected_months": len(expected),
                "missing_months": len(missing),
                "duplicate_dates": len(dupes),
                "outlier_mom_moves": mom_flags,
                "start": sub.index.min() if len(sub) else None,
                "end": sub.index.max() if len(sub) else None,
                "mean_price": float(sub["price"].mean()) if len(sub) else None,
                "std_price": float(sub["price"].std()) if len(sub) else None,
            }
        )

    issues_df = pd.DataFrame(issues)
    summary_df = pd.DataFrame(summaries)

    lines = [
        "# Data QA Report (TN monthly aggregate)",
        "",
        f"Expected monthly grid: {start} to {end}",
        f"Month-over-month flag threshold: |change| >= {outlier_pct_threshold}%",
        "",
        "## Per crop summary",
        "",
        _df_to_md(summary_df) if len(summary_df) else "_no data_",
        "",
        "## Issue counts",
        "",
    ]
    if issues_df.empty:
        lines.append("No issues flagged.")
    else:
        lines.append(_df_to_md(issues_df.groupby(["crop", "issue"]).size().unstack(fill_value=0)))
        lines.append("")
        lines.append(f"Total flagged issues: {len(issues_df)}")

    return issues_df, summary_df, "\n".join(lines)


def impute_missing_months(
    df: pd.DataFrame,
    crops: list[str],
    *,
    start: str = "2011-01-01",
    end: str = "2024-12-01",
) -> pd.DataFrame:
    """Linear interpolate missing months per crop (for modeling experiments)."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    expected = expected_month_range(start, end)
    parts: list[pd.DataFrame] = []

    for crop in crops:
        sub = df[df["crop"] == crop].set_index("date").sort_index()
        sub = sub.reindex(expected)
        sub["crop"] = crop
        sub["price"] = sub["price"].interpolate(method="linear").ffill().bfill()
        sub["imputed"] = ~sub.index.isin(df[df["crop"] == crop]["date"])
        sub = sub.reset_index().rename(columns={"index": "date"})
        parts.append(sub)

    out = pd.concat(parts, ignore_index=True)
    out["source"] = "tn_wholesale_agg_imputed"
    return out
