from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from commodity_pricing.features import feature_columns
from commodity_pricing.metrics import all_metrics

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def _fit_sarima_forecast(
    train_prices: pd.Series,
    n_forecast: int,
) -> np.ndarray:
    """Auto-SARIMA on monthly train series; fallback to naive if fit fails."""
    y = train_prices.astype(float).values
    if len(y) < 24:
        return np.full(n_forecast, y[-1])

    try:
        from pmdarima import auto_arima

        model = auto_arima(
            y,
            seasonal=True,
            m=12,
            stepwise=True,
            suppress_warnings=True,
            error_action="ignore",
            max_p=3,
            max_q=3,
            max_P=2,
            max_Q=2,
            max_d=1,
            max_D=1,
            n_jobs=1,
        )
        fc, _ = model.predict(n_periods=n_forecast, return_conf_int=True)
        return np.asarray(fc, dtype=float)
    except Exception:
        return np.full(n_forecast, y[-1])


def _ml_model(name: str):
    if name == "xgboost":
        return XGBRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            objective="reg:squarederror",
        )
    if name == "lightgbm":
        return LGBMRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            verbose=-1,
        )
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model: {name}")


def evaluate_crop(
    crop: str,
    train_feat: pd.DataFrame,
    test_feat: pd.DataFrame,
    train_monthly: pd.DataFrame,
    test_monthly: pd.DataFrame,
    ml_models: list[str],
    models_dir: Path,
) -> tuple[list[dict], pd.DataFrame]:
    """Train/evaluate all models for one crop; return metric rows and prediction frame."""
    feat_cols = feature_columns()
    X_train = train_feat[feat_cols].fillna(0.0)
    y_train = train_feat["target_price"].values
    X_test = test_feat[feat_cols].fillna(0.0)
    y_test = test_feat["target_price"].values
    dates_test = test_feat["date"].values

    preds: dict[str, np.ndarray] = {
        "naive_last": test_feat["price_lag_1"].values,
        "seasonal_naive": test_feat["price_lag_12"].values,
    }

    tm = train_monthly.sort_values("date")
    test_m = test_monthly.sort_values("date")
    preds["sarima"] = _fit_sarima_forecast(tm["price"], len(test_m))

    rows: list[dict] = []
    for ml_name in ml_models:
        est = _ml_model(ml_name)
        est.fit(X_train, y_train)
        pred = est.predict(X_test)
        preds[ml_name] = pred
        joblib.dump(est, models_dir / f"{ml_name}_{crop}.joblib")

    pred_frames = []
    for model_name, pred in preds.items():
        m = all_metrics(y_test, pred)
        rows.append({"crop": crop, "model": model_name, "n_test": len(y_test), **m})
        pred_frames.append(
            pd.DataFrame(
                {
                    "date": dates_test,
                    "crop": crop,
                    "model": model_name,
                    "actual": y_test,
                    "predicted": pred,
                }
            )
        )

    return rows, pd.concat(pred_frames, ignore_index=True)


def plot_backtest(
    pred_df: pd.DataFrame,
    crop: str,
    out_path: Path,
    best_model: str,
) -> None:
    sub = pred_df[pred_df["crop"] == crop]
    actual = sub[sub["model"] == best_model][["date", "actual"]].drop_duplicates()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(actual["date"], actual["actual"], label="Actual", linewidth=2)
    for model in [best_model, "naive_last", "sarima"]:
        if model not in sub["model"].values:
            continue
        s = sub[sub["model"] == model]
        ax.plot(s["date"], s["predicted"], label=model, alpha=0.85)
    ax.set_title(f"{crop} — backtest 2021–2024")
    ax.set_ylabel("Rs/quintal")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def run_backtest(
    crops: list[str],
    train_feat: pd.DataFrame,
    test_feat: pd.DataFrame,
    train_monthly: pd.DataFrame,
    test_monthly: pd.DataFrame,
    artifacts_root: Path,
    ml_models: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if ml_models is None:
        ml_models = ["xgboost", "lightgbm", "random_forest"]

    models_dir = artifacts_root / "models"
    metrics_dir = artifacts_root / "metrics"
    plots_dir = metrics_dir / "plots"
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    all_preds: list[pd.DataFrame] = []

    for crop in crops:
        trf = train_feat[train_feat["crop"] == crop]
        tef = test_feat[test_feat["crop"] == crop]
        trm = train_monthly[train_monthly["crop"] == crop]
        tem = test_monthly[test_monthly["crop"] == crop]
        if tef.empty:
            continue
        rows, pdf = evaluate_crop(
            crop, trf, tef, trm, tem, ml_models, models_dir
        )
        all_rows.extend(rows)
        all_preds.append(pdf)

        best = min(rows, key=lambda r: r["mae"])
        plot_backtest(
            pdf,
            crop,
            plots_dir / f"backtest_{crop}.png",
            best_model=best["model"],
        )

    summary = pd.DataFrame(all_rows)
    predictions = pd.concat(all_preds, ignore_index=True)

    best_per_crop = (
        summary.sort_values("mae")
        .groupby("crop", as_index=False)
        .first()
        .rename(columns={"model": "best_model"})
    )
    summary.to_csv(metrics_dir / "backtest_summary.csv", index=False)
    best_per_crop.to_csv(metrics_dir / "best_model_per_crop.csv", index=False)
    predictions.to_csv(metrics_dir / "backtest_predictions.csv", index=False)

    return summary, best_per_crop
