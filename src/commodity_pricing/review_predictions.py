"""
Generate a professional forecast review package: charts, tables, HTML report.
"""
from __future__ import annotations

import base64
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    plt.style.use("ggplot")


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def _fig_to_base64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _annual_means(forecast: pd.DataFrame) -> pd.DataFrame:
    f = forecast.copy()
    f["year"] = f["date"].dt.year
    return (
        f.groupby(["crop", "year"], as_index=False)
        .agg(
            mean_price=("predicted_price", "mean"),
            min_price=("predicted_price", "min"),
            max_price=("predicted_price", "max"),
        )
    )


def build_forecast_summary(
    forecast: pd.DataFrame,
    history: pd.DataFrame,
    best_models: pd.DataFrame,
    backtest_metrics: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict] = []
    hist_end = history["date"].max() if not history.empty else pd.NaT

    for crop in forecast["crop"].unique():
        fc = forecast[forecast["crop"] == crop].sort_values("date")
        h = history[history["crop"] == crop].sort_values("date")
        last_hist = float(h["price"].iloc[-1]) if not h.empty else np.nan
        fc_mean = float(fc["predicted_price"].mean())
        fc_start = float(fc["predicted_price"].iloc[0])
        fc_end = float(fc["predicted_price"].iloc[-1])
        change_pct = ((fc_end / last_hist) - 1.0) * 100.0 if last_hist else np.nan

        model = "unknown"
        if not best_models.empty and crop in best_models["crop"].values:
            model = str(best_models.loc[best_models["crop"] == crop, "best_model"].iloc[0])

        mae = rmse = mape = np.nan
        if not backtest_metrics.empty:
            sub = backtest_metrics[
                (backtest_metrics["crop"] == crop) & (backtest_metrics["model"] == model)
            ]
            if not sub.empty:
                mae = float(sub["mae"].iloc[0])
                rmse = float(sub["rmse"].iloc[0])
                mape = float(sub["mape"].iloc[0])

        rows.append(
            {
                "crop": crop,
                "model": model,
                "history_end": hist_end.date() if pd.notna(hist_end) else None,
                "last_hist_price_rs_quintal": round(last_hist, 2),
                "forecast_start": fc["date"].min().date(),
                "forecast_end": fc["date"].max().date(),
                "forecast_months": len(fc),
                "forecast_mean_rs_quintal": round(fc_mean, 2),
                "forecast_end_rs_quintal": round(fc_end, 2),
                "pct_change_vs_last_hist": round(change_pct, 2),
                "backtest_mae": round(mae, 2) if pd.notna(mae) else None,
                "backtest_rmse": round(rmse, 2) if pd.notna(rmse) else None,
                "backtest_mape_pct": round(mape, 2) if pd.notna(mape) else None,
            }
        )
    return pd.DataFrame(rows)


def plot_crop_review_panel(
    crop: str,
    history: pd.DataFrame,
    forecast: pd.DataFrame,
    backtest: pd.DataFrame,
    best_model: str,
    out_path: Path,
    backtest_rmse: float | None = None,
) -> None:
    h = history[history["crop"] == crop].sort_values("date")
    f = forecast[forecast["crop"] == crop].sort_values("date")
    bt = backtest[(backtest["crop"] == crop) & (backtest["model"] == best_model)].sort_values("date")

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=False)

    # Panel 1: Full history
    ax0 = axes[0]
    ax0.plot(h["date"], h["price"], color="#1f77b4", linewidth=1.8, label="Observed (TN)")
    ax0.set_title(f"{crop} — Historical prices (monthly mean)", fontsize=11, fontweight="bold")
    ax0.set_ylabel("Rs / quintal")
    ax0.legend(loc="upper left")
    ax0.grid(True, alpha=0.35)

    # Panel 2: Backtest 2021-2024
    ax1 = axes[1]
    if not bt.empty:
        ax1.plot(bt["date"], bt["actual"], color="#2ca02c", linewidth=2, label="Actual")
        ax1.plot(bt["date"], bt["predicted"], color="#ff7f0e", linewidth=1.8, linestyle="--", label="Predicted")
        ax1.fill_between(
            bt["date"],
            bt["predicted"] - (backtest_rmse or 0),
            bt["predicted"] + (backtest_rmse or 0),
            alpha=0.15,
            color="#ff7f0e",
            label="± RMSE band",
        )
    ax1.set_title(f"Backtest window (2021–2024) — model: {best_model}", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Rs / quintal")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.35)

    # Panel 3: Forecast 2025-2028
    ax2 = axes[2]
    if not h.empty:
        ax2.plot(h["date"].tail(24), h["price"].tail(24), color="#1f77b4", linewidth=1.5, label="Recent history")
    ax2.plot(f["date"], f["predicted_price"], color="#d62728", linewidth=2.2, marker="o", markersize=3, label="Forecast")
    if backtest_rmse and not f.empty:
        ax2.fill_between(
            f["date"],
            f["predicted_price"] - backtest_rmse,
            f["predicted_price"] + backtest_rmse,
            alpha=0.2,
            color="#d62728",
            label="Indicative ± RMSE",
        )
    ax2.axvline(h["date"].max() if not h.empty else f["date"].min(), color="gray", linestyle=":", alpha=0.8)
    ax2.set_title("Forecast horizon (2025–2028)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Rs / quintal")
    ax2.set_xlabel("Date")
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.35)

    fig.suptitle(f"{crop} — Price review dashboard", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_all_crops_overview(
    history: pd.DataFrame,
    forecast: pd.DataFrame,
    crops: list[str],
    out_path: Path,
) -> None:
    n = len(crops)
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.8 * n), sharex=True)
    if n == 1:
        axes = [axes]
    for ax, crop in zip(axes, crops):
        h = history[history["crop"] == crop]
        f = forecast[forecast["crop"] == crop]
        ax.plot(h["date"], h["price"], color="#1f77b4", linewidth=1.2, alpha=0.85)
        ax.plot(f["date"], f["predicted_price"], color="#d62728", linewidth=1.8, linestyle="--")
        ax.axvline(h["date"].max(), color="gray", linestyle=":", alpha=0.6)
        ax.set_ylabel(f"{crop}\n(Rs/q)", fontsize=9)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Date")
    fig.suptitle("Tamil Nadu — All crops: history and 4-year forecast", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_annual_forecast_bars(annual: pd.DataFrame, crops: list[str], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    years = sorted(annual["year"].unique())
    x = np.arange(len(years))
    width = 0.15
    for i, crop in enumerate(crops):
        sub = annual[annual["crop"] == crop]
        vals = [sub.loc[sub["year"] == y, "mean_price"].iloc[0] if y in sub["year"].values else 0 for y in years]
        ax.bar(x + i * width, vals, width, label=crop)
    ax.set_xticks(x + width * (len(crops) - 1) / 2)
    ax.set_xticklabels(years)
    ax.set_title("Mean forecast price by year (2025–2028)", fontweight="bold")
    ax.set_ylabel("Rs / quintal")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_crop_end_comparison(summary: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    s = summary.sort_values("forecast_end_rs_quintal", ascending=True)
    colors = plt.cm.viridis(np.linspace(0.2, 0.85, len(s)))
    ax.barh(s["crop"], s["forecast_end_rs_quintal"], color=colors)
    ax.set_xlabel("Forecast price (Dec 2028 / constant path), Rs per quintal")
    ax.set_title("Cross-crop comparison — end of forecast horizon", fontweight="bold")
    ax.grid(True, axis="x", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_html_report(
    out_path: Path,
    summary: pd.DataFrame,
    annual: pd.DataFrame,
    variant: str,
    image_paths: dict[str, Path],
    cfg_note: str,
) -> None:
    overview_b64 = ""
    if image_paths.get("overview") and image_paths["overview"].is_file():
        overview_b64 = base64.b64encode(image_paths["overview"].read_bytes()).decode("ascii")

    crop_sections = ""
    for crop in summary["crop"]:
        img_path = image_paths.get(f"crop_{crop}")
        img_tag = ""
        if img_path and img_path.is_file():
            b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            img_tag = f'<img class="chart" src="data:image/png;base64,{b64}" alt="{crop}"/>'

        row = summary[summary["crop"] == crop].iloc[0]
        crop_sections += f"""
        <section class="crop-block">
          <h2>{crop}</h2>
          <div class="metrics">
            <span><b>Model:</b> {row['model']}</span>
            <span><b>Last hist. price:</b> {row['last_hist_price_rs_quintal']:,.0f} Rs/q</span>
            <span><b>Forecast mean:</b> {row['forecast_mean_rs_quintal']:,.0f} Rs/q</span>
            <span><b>Backtest MAPE:</b> {row['backtest_mape_pct']}%</span>
          </div>
          {img_tag}
        </section>
        """

    summary_html = summary.to_html(index=False, float_format=lambda x: f"{x:,.2f}" if isinstance(x, float) else x)
    annual_html = annual.to_html(index=False, float_format=lambda x: f"{x:,.2f}" if isinstance(x, float) else x)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>Commodity Price Forecast Review — {variant}</title>
  <style>
    body {{ font-family: 'Segoe UI', system-ui, sans-serif; margin: 0; background: #f4f6f9; color: #1a1a2e; }}
    header {{ background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%); color: #fff;
              padding: 2rem 2.5rem; }}
    header h1 {{ margin: 0 0 0.5rem 0; font-size: 1.75rem; }}
    header p {{ margin: 0; opacity: 0.9; font-size: 0.95rem; }}
    main {{ max-width: 1100px; margin: 0 auto; padding: 2rem 1.5rem 3rem; }}
    .card {{ background: #fff; border-radius: 10px; box-shadow: 0 2px 12px rgba(0,0,0,0.08);
             padding: 1.5rem; margin-bottom: 1.5rem; }}
    h2 {{ color: #0f3460; border-bottom: 2px solid #e94560; padding-bottom: 0.35rem; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 0.88rem; }}
    th {{ background: #0f3460; color: #fff; padding: 0.6rem; text-align: left; }}
    td {{ padding: 0.5rem 0.6rem; border-bottom: 1px solid #eee; }}
    tr:nth-child(even) {{ background: #f8f9fc; }}
    .chart {{ max-width: 100%; height: auto; border-radius: 6px; margin-top: 1rem; }}
    .metrics {{ display: flex; flex-wrap: wrap; gap: 1rem; margin: 0.75rem 0; font-size: 0.9rem; }}
    .metrics span {{ background: #eef2ff; padding: 0.35rem 0.75rem; border-radius: 4px; }}
    .note {{ font-size: 0.85rem; color: #555; line-height: 1.5; }}
    footer {{ text-align: center; padding: 1rem; color: #666; font-size: 0.8rem; }}
  </style>
</head>
<body>
  <header>
    <h1>Commodity Price Forecast — Review Report</h1>
    <p>Tamil Nadu wholesale prices · Five crops · Horizon 2025–2028 · Dataset: {variant}</p>
    <p>{cfg_note}</p>
  </header>
  <main>
    <div class="card">
      <h2>Executive summary</h2>
      <p class="note">
        This report combines <strong>historical TN prices</strong>, <strong>2021–2024 backtest</strong>
        performance, and the <strong>2025–2028 forecast</strong>. Review charts before using numbers in policy
        or publication. Indicative uncertainty bands use backtest RMSE (not true forecast intervals).
      </p>
      {"<img class='chart' src='data:image/png;base64," + overview_b64 + "' alt='overview'/>" if overview_b64 else ""}
    </div>
    <div class="card">
      <h2>Forecast summary by crop</h2>
      {summary_html}
    </div>
    <div class="card">
      <h2>Annual mean forecast (2025–2028)</h2>
      {annual_html}
    </div>
    {crop_sections}
  </main>
  <footer>Generated by commodity_pricing_1 · scripts/07_review_predictions.py</footer>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")


def run_forecast_review(
    root: Path,
    crops: list[str],
    variant: str = "global",
    history_file: str = "tn_monthly_agg_imputed.csv",
) -> Path:
    """
    variant: 'global' | 'imputed' | 'raw' — selects forecast/metrics file suffix.
    """
    proc = root / "data" / "processed"
    art = root / "artifacts"
    review_dir = art / "review" / variant
    review_dir.mkdir(parents=True, exist_ok=True)

    if variant == "raw":
        tag = "_v2"
        hist_file = "tn_monthly_agg.csv"
    elif variant == "imputed":
        tag = "_imputed"
        hist_file = history_file
    else:
        tag = "_global"
        hist_file = history_file

    forecast_path = art / "forecasts" / f"future_prices_all_crops{tag}.csv"
    if not forecast_path.is_file():
        forecast_path = art / "forecasts" / "future_prices_all_crops.csv"

    history = pd.read_csv(proc / hist_file, parse_dates=["date"])
    forecast = pd.read_csv(forecast_path, parse_dates=["date"])
    best_models = _load_csv(art / "metrics" / f"best_model_per_crop{tag}.csv")
    backtest_summary = _load_csv(art / "metrics" / f"backtest_summary{tag}.csv")
    backtest_pred = _load_csv(art / "metrics" / f"backtest_predictions{tag}.csv")

    summary = build_forecast_summary(forecast, history, best_models, backtest_summary)
    annual = _annual_means(forecast)

    summary.to_csv(review_dir / "forecast_review_summary.csv", index=False)
    annual.to_csv(review_dir / "forecast_annual_means.csv", index=False)

    image_paths: dict[str, Path] = {}

    overview_path = review_dir / "dashboard_all_crops.png"
    plot_all_crops_overview(history, forecast, crops, overview_path)
    image_paths["overview"] = overview_path

    plot_annual_forecast_bars(annual, crops, review_dir / "annual_forecast_by_year.png")
    plot_crop_end_comparison(summary, review_dir / "crop_forecast_comparison.png")

    for crop in crops:
        model = "naive_last"
        rmse = None
        if not best_models.empty and crop in best_models["crop"].values:
            model = str(best_models.loc[best_models["crop"] == crop, "best_model"].iloc[0])
        if not backtest_summary.empty:
            sub = backtest_summary[
                (backtest_summary["crop"] == crop) & (backtest_summary["model"] == model)
            ]
            if not sub.empty:
                rmse = float(sub["rmse"].iloc[0])
        p = review_dir / f"review_{crop}.png"
        plot_crop_review_panel(crop, history, forecast, backtest_pred, model, p, rmse)
        image_paths[f"crop_{crop}"] = p

    cfg_note = (
        "Train: 2011–2020 · Backtest: 2021–2024 · Forecast: 2025–2028 · "
        "Prices in Rs per quintal (TN mean wholesale)."
    )
    html_path = review_dir / "forecast_review_report.html"
    write_html_report(html_path, summary, annual, variant, image_paths, cfg_note)

    return html_path
