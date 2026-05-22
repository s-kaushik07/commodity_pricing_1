from __future__ import annotations

import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from commodity_pricing.features import build_features, ml_feature_columns, season_from_month
from commodity_pricing.load_global import global_feature_columns, merge_global_into_features
from commodity_pricing.train_eval import _fit_sarima_forecast
from commodity_pricing.train_eval_improved import _fit_ml_with_val, _ml_model_tuned


def future_month_stamps(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(start=start, end=end, freq="MS")


def load_best_models(path: Path, crops: list[str]) -> dict[str, str]:
    df = pd.read_csv(path)
    pick = dict(zip(df["crop"], df["best_model"]))
    fallback = "naive_last"
    return {c: pick.get(c, fallback) for c in crops}


def _parse_blend_model(name: str) -> tuple[str, str] | None:
    m = re.fullmatch(r"blend_naive_(.+)", name)
    if m:
        return "blend", m.group(1)
    return None


def _history_frame(monthly: pd.DataFrame, crop: str) -> pd.DataFrame:
    h = monthly[monthly["crop"] == crop].sort_values("date")[["date", "price"]].copy()
    h["date"] = pd.to_datetime(h["date"])
    return h.reset_index(drop=True)


def _iterative_naive(history: pd.Series, dates: pd.DatetimeIndex, seasonal: bool = False) -> np.ndarray:
    series = history.astype(float).tolist()
    preds: list[float] = []
    for _ in dates:
        if seasonal and len(series) >= 12:
            preds.append(float(series[-12]))
        else:
            preds.append(float(series[-1]))
        series.append(preds[-1])
    return np.asarray(preds)


def _features_for_step(
    dt: pd.Timestamp,
    prices: list[float],
    global_vals: dict[str, float] | None = None,
) -> dict:
    """Features to predict month dt using only prices strictly before dt."""
    p = pd.Series(prices, dtype=float)
    month = dt.month
    lag12 = float(p.iloc[-12]) if len(p) >= 12 else np.nan
    row = {
        "month": month,
        "quarter": (month - 1) // 3 + 1,
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
        "price_lag_1": float(p.iloc[-1]),
        "price_lag_3": float(p.iloc[-3]) if len(p) >= 3 else np.nan,
        "price_lag_12": lag12,
        "roll_mean_3": float(p.iloc[-3:].mean()) if len(p) >= 3 else np.nan,
        "roll_mean_12": float(p.iloc[-12:].mean()) if len(p) >= 12 else float(p.mean()),
        "roll_std_12": float(p.iloc[-12:].std()) if len(p) >= 12 else np.nan,
        "price_yoy": (float(p.iloc[-1]) / lag12 - 1.0) if lag12 > 0 else np.nan,
    }
    if global_vals:
        row.update(global_vals)
    return row


def _fit_ml_full(crop: str, full_feat: pd.DataFrame, ml_name: str, feat_cols: list[str]):
    tr = full_feat[full_feat["crop"] == crop].sort_values("date")
    val_start = pd.Timestamp("2018-01-01")
    tr_fit = tr[tr["date"] < val_start]
    tr_val = tr[tr["date"] >= val_start]
    return _fit_ml_with_val(
        ml_name,
        tr_fit[feat_cols].fillna(0.0),
        tr_fit["target_price"].values,
        tr_val[feat_cols].fillna(0.0),
        tr_val["target_price"].values,
    )


def _iterative_ml(
    crop: str,
    history: pd.DataFrame,
    future_dates: pd.DatetimeIndex,
    ml_name: str,
    full_feat: pd.DataFrame,
    feat_cols: list[str],
) -> tuple[np.ndarray, object]:
    est = _fit_ml_full(crop, full_feat, ml_name, feat_cols)
    sub = full_feat[full_feat["crop"] == crop].sort_values("date")
    gvals: dict[str, float] | None = None
    gcols = [c for c in global_feature_columns() if c in sub.columns]
    if gcols:
        last = sub.iloc[-1]
        gvals = {c: float(last[c]) for c in gcols if pd.notna(last[c])}
    prices = history["price"].astype(float).tolist()
    preds: list[float] = []
    for dt in future_dates:
        row = pd.DataFrame([_features_for_step(dt, prices, gvals)])
        pred = float(est.predict(row[feat_cols].fillna(0.0))[0])
        preds.append(pred)
        prices.append(pred)
    return np.asarray(preds), est


def forecast_one_crop(
    crop: str,
    model_name: str,
    monthly: pd.DataFrame,
    future_dates: pd.DatetimeIndex,
    models_dir: Path,
    global_prices: pd.DataFrame | None = None,
    feat_cols: list[str] | None = None,
) -> pd.DataFrame:
    hist = _history_frame(monthly, crop)
    hist_prices = hist.set_index("date")["price"]

    feat_cols = feat_cols or ml_feature_columns()
    full_monthly = monthly[monthly["crop"] == crop][["date", "crop", "price"]].copy()
    full_feat = build_features(full_monthly)
    if global_prices is not None:
        full_feat = merge_global_into_features(full_feat, global_prices)
        feat_cols = list(dict.fromkeys(feat_cols + [c for c in global_feature_columns() if c in full_feat.columns]))

    blend = _parse_blend_model(model_name)
    if model_name == "naive_last":
        pred = _iterative_naive(hist_prices, future_dates, seasonal=False)
    elif model_name == "seasonal_naive":
        pred = _iterative_naive(hist_prices, future_dates, seasonal=True)
    elif model_name == "sarima":
        pred = _fit_sarima_forecast(hist_prices, len(future_dates))
    elif blend:
        _, ml_name = blend
        naive = _iterative_naive(hist_prices, future_dates, seasonal=False)
        ml, est = _iterative_ml(crop, hist, future_dates, ml_name, full_feat, feat_cols)
        pred = 0.5 * naive + 0.5 * ml
        model_name = f"blend_naive_{ml_name}"
        joblib.dump(est, models_dir / f"future_{model_name}_{crop}.joblib")
    elif model_name in ("xgboost", "lightgbm", "random_forest"):
        pred, est = _iterative_ml(crop, hist, future_dates, model_name, full_feat, feat_cols)
        joblib.dump(est, models_dir / f"future_{model_name}_{crop}.joblib")
    else:
        pred = _iterative_naive(hist_prices, future_dates, seasonal=False)
        model_name = "naive_last"

    last_hist_date = hist["date"].max()
    last_hist_price = float(hist_prices.iloc[-1])

    return pd.DataFrame(
        {
            "date": future_dates,
            "crop": crop,
            "predicted_price": pred,
            "model": model_name,
            "last_hist_date": last_hist_date,
            "last_hist_price": last_hist_price,
            "price_unit": "Rs_per_quintal",
            "region": "Tamil Nadu",
        }
    )


def _append_rs_per_kg_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "predicted_price" in out.columns:
        out["predicted_price_Rs_per_quintal"] = out["predicted_price"].astype(float)
        out["predicted_price_Rs_per_kg"] = out["predicted_price_Rs_per_quintal"] / 100.0
    if "last_hist_price" in out.columns:
        out["last_hist_price_Rs_per_kg"] = out["last_hist_price"].astype(float) / 100.0
    return out


def plot_forecast(
    monthly: pd.DataFrame,
    forecast_df: pd.DataFrame,
    crop: str,
    out_path: Path,
) -> None:
    hist = monthly[monthly["crop"] == crop].sort_values("date")
    fut = forecast_df[forecast_df["crop"] == crop].sort_values("date")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(hist["date"], hist["price"], label="History", linewidth=2)
    ax.plot(fut["date"], fut["predicted_price"], label="Forecast", linestyle="--", linewidth=2)
    ax.axvline(hist["date"].max(), color="gray", linestyle=":", alpha=0.7)
    ax.set_title(f"{crop} — forecast {fut['date'].min().date()} to {fut['date'].max().date()}")
    ax.set_ylabel("Rs/quintal")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def run_future_forecast(
    monthly: pd.DataFrame,
    crops: list[str],
    best_models: dict[str, str],
    future_dates: pd.DatetimeIndex,
    artifacts_root: Path,
    file_tag: str = "",
    global_prices: pd.DataFrame | None = None,
    feat_cols: list[str] | None = None,
) -> pd.DataFrame:
    models_dir = artifacts_root / "models"
    forecasts_dir = artifacts_root / "forecasts"
    plots_dir = forecasts_dir / (f"plots_{file_tag}" if file_tag else "plots")
    models_dir.mkdir(parents=True, exist_ok=True)
    forecasts_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    for crop in crops:
        model = best_models[crop]
        fc = forecast_one_crop(
            crop, model, monthly, future_dates, models_dir, global_prices, feat_cols
        )
        frames.append(fc)
        tag = f"_{file_tag}" if file_tag else ""
        fc.to_csv(forecasts_dir / f"forecast_{crop}_2025_2028{tag}.csv", index=False)
        rs_fc = _append_rs_per_kg_columns(fc)
        rs_fc.to_csv(
            forecasts_dir / f"forecast_{crop}_2025_2028{tag}_rs_per_kg.csv",
            index=False,
        )
        plot_forecast(monthly, fc, crop, plots_dir / f"forecast_{crop}.png")

    all_fc = pd.concat(frames, ignore_index=True)
    tag = f"_{file_tag}" if file_tag else ""
    all_fc.to_csv(forecasts_dir / f"future_prices_all_crops{tag}.csv", index=False)
    all_fc_rs = _append_rs_per_kg_columns(all_fc)
    all_fc_rs.to_csv(
        forecasts_dir / f"future_prices_all_crops{tag}_rs_per_kg.csv",
        index=False,
    )

    meta = pd.DataFrame(
        [{"crop": c, "model": best_models[c]} for c in crops]
    )
    meta.to_csv(forecasts_dir / f"models_used{tag}.csv", index=False)
    return all_fc
