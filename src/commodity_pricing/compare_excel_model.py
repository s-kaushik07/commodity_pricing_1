from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from commodity_pricing.metrics import all_metrics


def load_excel_actuals(proc_dir: Path, *, use_imputed: bool = True) -> pd.DataFrame:
    """Monthly prices parsed from Crop List TN.xlsx."""
    name = "tn_monthly_agg_imputed.csv" if use_imputed else "tn_monthly_agg.csv"
    df = pd.read_csv(proc_dir / name, parse_dates=["date"])
    out = df[["date", "crop", "price"]].copy()
    out = out.rename(columns={"price": "actual_excel"})
    out["excel_source"] = "Crop List TN.xlsx"
    return out


def load_model_predictions(
    metrics_dir: Path,
    variant: str,
    best_only: bool = True,
) -> pd.DataFrame:
    tag = {"raw": "_v2", "imputed": "_imputed", "global": "_global"}.get(variant, "_global")
    pred = pd.read_csv(metrics_dir / f"backtest_predictions{tag}.csv", parse_dates=["date"])
    if best_only:
        best = pd.read_csv(metrics_dir / f"best_model_per_crop{tag}.csv")
        keep = set(zip(best["crop"], best["best_model"]))
        pred = pred[pred.apply(lambda r: (r["crop"], r["model"]) in keep, axis=1)]
    pred = pred.rename(columns={"actual": "actual_backtest", "predicted": "model_predicted"})
    return pred


def build_comparison_table(
    actuals: pd.DataFrame,
    preds: pd.DataFrame,
    *,
    year_start: int | None = None,
    year_end: int | None = None,
) -> pd.DataFrame:
    """Side-by-side: Excel actual vs model prediction (same dates)."""
    cols = ["date", "crop", "model", "model_predicted"]
    if "actual_backtest" in preds.columns:
        cols.append("actual_backtest")
    p = preds[cols].drop_duplicates(subset=["date", "crop"])
    a = actuals[["date", "crop", "actual_excel", "excel_source"]].copy()

    merged = a.merge(p, on=["date", "crop"], how="inner")
    if year_start is not None:
        merged = merged[merged["date"].dt.year >= year_start]
    if year_end is not None:
        merged = merged[merged["date"].dt.year <= year_end]

    merged["difference"] = merged["model_predicted"] - merged["actual_excel"]
    merged["abs_error"] = merged["difference"].abs()
    merged["pct_error"] = np.where(
        merged["actual_excel"] > 0,
        (merged["abs_error"] / merged["actual_excel"]) * 100.0,
        np.nan,
    )

    return merged.sort_values(["crop", "date"]).reset_index(drop=True)


def summarize_by_crop(comp: pd.DataFrame, train_end_year: int = 2020) -> pd.DataFrame:
    rows: list[dict] = []
    for crop in comp["crop"].unique():
        sub = comp[comp["crop"] == crop]
        test = sub[sub["date"].dt.year > train_end_year]
        if test.empty:
            continue
        y_true = test["actual_excel"].values
        y_pred = test["model_predicted"].values
        m = all_metrics(y_true, y_pred)
        rows.append(
            {
                "crop": crop,
                "model_used": test["model"].iloc[0],
                "comparison_period": f"{test['date'].min().date()} to {test['date'].max().date()}",
                "months_compared": len(test),
                "MAE_Rs_per_quintal": round(m["mae"], 2),
                "RMSE_Rs_per_quintal": round(m["rmse"], 2),
                "MAPE_percent": round(m["mape"], 2),
                "training_note": "Model trained on 2011-2020 only; these months were NOT in training",
            }
        )
    return pd.DataFrame(rows)


def summarize_by_year(comp: pd.DataFrame) -> pd.DataFrame:
    c = comp.copy()
    c["year"] = c["date"].dt.year
    return (
        c.groupby(["crop", "year", "model"], as_index=False)
        .agg(
            months=("date", "count"),
            mean_actual_excel=("actual_excel", "mean"),
            mean_model_predicted=("model_predicted", "mean"),
            mean_abs_error=("abs_error", "mean"),
            mean_pct_error=("pct_error", "mean"),
        )
        .round(2)
    )


def plot_comparison(
    comp: pd.DataFrame,
    crop: str,
    out_path: Path,
    train_end_year: int = 2020,
) -> None:
    sub = comp[comp["crop"] == crop].sort_values("date")
    model = sub["model"].iloc[0] if not sub.empty else ""

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})

    ax1.plot(sub["date"], sub["actual_excel"], color="#1f77b4", linewidth=2, marker="o", markersize=3, label="Excel (TN parsed)")
    ax1.plot(
        sub["date"],
        sub["model_predicted"],
        color="#d62728",
        linewidth=1.8,
        linestyle="--",
        marker="s",
        markersize=3,
        label=f"Model ({model})",
    )
    ax1.axvline(pd.Timestamp(f"{train_end_year}-12-31"), color="gray", linestyle=":", alpha=0.8, label="Train end")
    ax1.set_title(
        f"{crop} — Excel actual vs model prediction (after training on 2011–{train_end_year})",
        fontweight="bold",
    )
    ax1.set_ylabel("Rs / quintal")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.35)

    ax2.bar(sub["date"], sub["difference"], color=np.where(sub["difference"] >= 0, "#2ca02c", "#ff7f0e"), alpha=0.7, width=20)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_ylabel("Pred − Excel")
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _instructions_df(years: tuple[int, int]) -> pd.DataFrame:
    lines = [
        ("How to read this workbook", ""),
        ("", ""),
        ("Sheet: Summary", "Errors per crop — lower MAE / MAPE is better"),
        ("Sheet: By_Year", "Average Excel price vs model price each year"),
        ("Sheets: Rice, Wheat, ...", "Every month: actual_excel vs model_predicted"),
        ("Sheet: All_Months", "Full table for all crops"),
        ("", ""),
        ("actual_excel", "Price from Crop List TN.xlsx (your upload)"),
        ("model_predicted", f"Model forecast for {years[0]}-{years[1]} (trained on 2011-2020 only)"),
        ("difference", "model_predicted minus actual_excel"),
        ("pct_error", "Absolute percent error vs Excel"),
    ]
    return pd.DataFrame(lines, columns=["Topic", "Description"])


def write_simple_excel_workbook(
    comp: pd.DataFrame,
    out_path: Path,
    *,
    compare_years: tuple[int, int] = (2021, 2024),
) -> None:
    """Last N years: model-predicted monthly prices only (simple review workbook)."""
    sub = comp.sort_values(["crop", "date"]).copy()
    sub["year"] = sub["date"].dt.year
    sub["month"] = sub["date"].dt.month

    monthly = sub[["year", "month", "date", "crop", "model_predicted", "model"]].copy()
    monthly.columns = [
        "year",
        "month",
        "date",
        "crop",
        "predicted_price_Rs_per_quintal",
        "model_name",
    ]

    summary_rows: list[dict] = []
    for crop in sorted(sub["crop"].unique()):
        c = sub[sub["crop"] == crop]
        summary_rows.append(
            {
                "crop": crop,
                "model_name": c["model"].iloc[0],
                "years": f"{compare_years[0]}-{compare_years[1]}",
                "months": len(c),
                "avg_predicted_Rs_per_quintal": round(c["model_predicted"].mean(), 2),
                "min_predicted": round(c["model_predicted"].min(), 2),
                "max_predicted": round(c["model_predicted"].max(), 2),
            }
        )
    summary = pd.DataFrame(summary_rows)

    note = pd.DataFrame(
        [
            (
                "About",
                f"Model-predicted monthly prices for {compare_years[0]}-{compare_years[1]} "
                f"(trained on 2011-2020 only). Units: Rs per quintal from TN crop data pipeline.",
            ),
        ],
        columns=["Topic", "Description"],
    )

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        note.to_excel(writer, sheet_name="Note", index=False)
        summary.to_excel(writer, sheet_name="Summary", index=False)
        monthly.to_excel(writer, sheet_name="Predictions_2021_2024", index=False)

    _format_workbook(out_path)


def write_excel_workbook(
    comp: pd.DataFrame,
    summary_crop: pd.DataFrame,
    summary_year: pd.DataFrame,
    out_path: Path,
    *,
    compare_years: tuple[int, int] = (2021, 2024),
) -> None:
    """Full comparison workbook (actual vs model). Kept for detailed analysis."""
    display = comp[
        [
            "date",
            "crop",
            "actual_excel",
            "model_predicted",
            "difference",
            "abs_error",
            "pct_error",
            "model",
        ]
    ].copy()
    display.columns = [
        "date",
        "crop",
        "price_from_Excel_Rs_quintal",
        "model_prediction_Rs_quintal",
        "difference_pred_minus_excel",
        "absolute_error",
        "percent_error",
        "model_name",
    ]

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        _instructions_df(compare_years).to_excel(writer, sheet_name="How_To_Read", index=False)
        summary_crop.to_excel(writer, sheet_name="Summary", index=False)
        summary_year.to_excel(writer, sheet_name="By_Year", index=False)
        for crop in sorted(comp["crop"].unique()):
            sheet = crop[:31]
            display[display["crop"] == crop].to_excel(writer, sheet_name=sheet, index=False)
        display.to_excel(writer, sheet_name="All_Months", index=False)

    _format_workbook(out_path)


def _format_workbook(path: Path) -> None:
    try:
        from openpyxl import load_workbook
        from openpyxl.styles import Font, PatternFill

        wb = load_workbook(path)
        header_fill = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True)
        for ws in wb.worksheets:
            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = header_font
            for col in ws.columns:
                max_len = max(len(str(c.value or "")) for c in col[:50])
                ws.column_dimensions[col[0].column_letter].width = min(max_len + 2, 40)
        wb.save(path)
    except Exception:
        pass


def run_excel_vs_model_comparison(
    root: Path,
    crops: list[str],
    *,
    variant: str = "global",
    use_imputed: bool = True,
    compare_years: tuple[int, int] = (2021, 2024),
    train_end_year: int = 2020,
) -> Path:
    proc = root / "data" / "processed"
    metrics_dir = root / "artifacts" / "metrics"
    out_dir = root / "artifacts" / "comparison" / variant
    out_dir.mkdir(parents=True, exist_ok=True)

    actuals = load_excel_actuals(proc, use_imputed=use_imputed)
    preds = load_model_predictions(metrics_dir, variant, best_only=True)

    comp = build_comparison_table(
        actuals,
        preds,
        year_start=compare_years[0],
        year_end=compare_years[1],
    )
    summary_crop = summarize_by_crop(comp, train_end_year=train_end_year)
    summary_year = summarize_by_year(comp)

    comp.to_csv(out_dir / "excel_vs_model_monthly.csv", index=False)
    summary_crop.to_csv(out_dir / "excel_vs_model_summary.csv", index=False)
    summary_year.to_csv(out_dir / "excel_vs_model_by_year.csv", index=False)

    xlsx_path = out_dir / "excel_vs_model_comparison.xlsx"
    write_simple_excel_workbook(comp, xlsx_path, compare_years=compare_years)

    # Fixed name at artifacts root — easy to find and open
    main_xlsx = root / "artifacts" / "Excel_vs_Model_Comparison.xlsx"
    write_simple_excel_workbook(comp, main_xlsx, compare_years=compare_years)

    for crop in crops:
        if crop in comp["crop"].values:
            plot_comparison(comp, crop, out_dir / f"compare_{crop}.png", train_end_year)

    plot_all = out_dir / "compare_all_crops.png"
    _plot_all_crops(comp, crops, plot_all, train_end_year)

    _write_readme(out_dir, compare_years, train_end_year, variant)
    return xlsx_path


def _plot_all_crops(comp: pd.DataFrame, crops: list[str], out_path: Path, train_end_year: int) -> None:
    n = len(crops)
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.6 * n), sharex=True)
    if n == 1:
        axes = [axes]
    for ax, crop in zip(axes, crops):
        sub = comp[comp["crop"] == crop]
        ax.plot(sub["date"], sub["actual_excel"], label="Excel", linewidth=1.5)
        ax.plot(sub["date"], sub["model_predicted"], label="Model", linewidth=1.5, linestyle="--")
        ax.set_ylabel(crop)
        ax.grid(True, alpha=0.3)
    axes[0].legend(loc="upper left")
    axes[-1].set_xlabel("Date")
    fig.suptitle(f"Excel vs model ({train_end_year + 1}+)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _write_readme(out_dir: Path, years: tuple[int, int], train_end: int, variant: str) -> None:
    text = f"""# Excel vs model comparison

## What is compared
- **actual_excel**: monthly price from `Crop List TN.xlsx` (parsed into CSV)
- **model_predicted**: forecast on each month using only data up to prior months; model trained on **2011–{train_end}** only
- **Period compared**: {years[0]}–{years[1]} (model did NOT train on these years)

## Files
- `excel_vs_model_comparison.xlsx` — simple workbook: Summary + Predictions_2021_2024
- `excel_vs_model_monthly.csv` — full month-by-month table
- `compare_*.png` — charts

## Columns
| Column | Meaning |
|--------|---------|
| actual_excel | Price from your uploaded TN Excel |
| model_predicted | Price predicted by the best backtest model |
| difference | model_predicted − actual_excel |
| pct_error | absolute % error |

Variant: {variant}
"""
    (out_dir / "README_comparison.md").write_text(text, encoding="utf-8")
