from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from xgboost import XGBRegressor

from commodity_pricing.features import ml_feature_columns as _default_ml_features
from commodity_pricing.metrics import all_metrics
from commodity_pricing.train_eval import _fit_sarima_forecast, plot_backtest

warnings.filterwarnings("ignore")


def _ml_model_tuned(name: str):
    """More regularized models + room for early stopping."""
    if name == "xgboost":
        return XGBRegressor(
            n_estimators=800,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            min_child_weight=3,
            random_state=42,
            objective="reg:squarederror",
        )
    if name == "lightgbm":
        return LGBMRegressor(
            n_estimators=800,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            min_child_samples=5,
            random_state=42,
            verbose=-1,
        )
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=150,
            max_depth=6,
            min_samples_leaf=4,
            random_state=42,
            n_jobs=-1,
        )
    raise ValueError(name)


def _param_distributions(name: str) -> dict[str, object]:
    if name == "xgboost":
        return {
            "n_estimators": [200, 400, 600, 800],
            "max_depth": [3, 4, 5, 6],
            "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08, 0.1],
            "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
            "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
            "reg_alpha": [0.0, 0.1, 0.5, 1.0],
            "reg_lambda": [0.5, 1.0, 2.0],
            "min_child_weight": [1, 2, 3, 5],
        }
    if name == "lightgbm":
        return {
            "n_estimators": [200, 400, 600, 800],
            "max_depth": [3, 4, 5, 6],
            "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08, 0.1],
            "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
            "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
            "reg_alpha": [0.0, 0.1, 0.5, 1.0],
            "reg_lambda": [0.5, 1.0, 2.0],
            "min_child_samples": [3, 5, 8, 12],
        }
    if name == "random_forest":
        return {
            "n_estimators": [150, 200, 250, 300],
            "max_depth": [4, 6, 8, 10, None],
            "min_samples_leaf": [1, 2, 3, 4, 5],
            "min_samples_split": [2, 4, 6, 8],
            "max_features": ["sqrt", "log2", None],
        }
    raise ValueError(name)


def _hyperparam_search(
    name: str,
    X: pd.DataFrame,
    y: np.ndarray,
    n_iter: int = 40,
    random_state: int = 42,
):
    param_distributions = _param_distributions(name)
    tscv = TimeSeriesSplit(n_splits=4)
    estimator = _ml_model_tuned(name)
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="neg_mean_absolute_error",
        cv=tscv,
        verbose=0,
        n_jobs=1,
        random_state=random_state,
        refit=True,
    )
    search.fit(X, y)
    return search.best_estimator_, search.best_params_


def _fit_ml_with_val(
    name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
):
    all_X = pd.concat([X_train, X_val], ignore_index=True)
    all_y = np.concatenate([y_train, y_val])
    if name in ("xgboost", "lightgbm", "random_forest"):
        est, _best = _hyperparam_search(name, all_X, all_y)
        return est

    if name == "xgboost":
        est = _ml_model_tuned(name)
        est.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        return est
    if name == "lightgbm":
        est = _ml_model_tuned(name)
        est.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
        )
        return est
    est = _ml_model_tuned(name)
    est.fit(X_train, y_train)
    return est


def evaluate_crop_improved(
    crop: str,
    train_feat: pd.DataFrame,
    test_feat: pd.DataFrame,
    train_monthly: pd.DataFrame,
    test_monthly: pd.DataFrame,
    ml_models: list[str],
    models_dir: Path,
    val_start: str = "2018-01-01",
    feat_cols: list[str] | None = None,
) -> tuple[list[dict], pd.DataFrame]:
    feat_cols = feat_cols or _default_ml_features()
    val_start_ts = pd.Timestamp(val_start)

    tr = train_feat.copy()
    tr_fit = tr[tr["date"] < val_start_ts]
    tr_val = tr[tr["date"] >= val_start_ts]

    X_fit = tr_fit[feat_cols].fillna(0.0)
    y_fit = tr_fit["target_price"].values
    X_val = tr_val[feat_cols].fillna(0.0)
    y_val = tr_val["target_price"].values

    X_test = test_feat[feat_cols].fillna(0.0)
    y_test = test_feat["target_price"].values
    dates_test = test_feat["date"].values

    naive = test_feat["price_lag_1"].values
    seasonal = test_feat["price_lag_12"].values

    preds: dict[str, np.ndarray] = {
        "naive_last": naive,
        "seasonal_naive": seasonal,
    }

    tm = train_monthly.sort_values("date")
    test_m = test_monthly.sort_values("date")
    preds["sarima"] = _fit_sarima_forecast(tm["price"], len(test_m))

    rows: list[dict] = []
    pred_frames = []

    for ml_name in ml_models:
        est = _fit_ml_with_val(ml_name, X_fit, y_fit, X_val, y_val)
        ml_pred = est.predict(X_test)
        preds[ml_name] = ml_pred
        preds[f"blend_naive_{ml_name}"] = 0.5 * naive + 0.5 * ml_pred
        joblib.dump(est, models_dir / f"{ml_name}_{crop}_v2.joblib")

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


def run_improved_backtest(
    crops: list[str],
    train_feat: pd.DataFrame,
    test_feat: pd.DataFrame,
    train_monthly: pd.DataFrame,
    test_monthly: pd.DataFrame,
    artifacts_root: Path,
    ml_models: list[str] | None = None,
    file_tag: str = "v2",
    feat_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if ml_models is None:
        ml_models = ["xgboost", "lightgbm", "random_forest"]

    models_dir = artifacts_root / "models"
    metrics_dir = artifacts_root / "metrics"
    plots_dir = metrics_dir / f"plots_{file_tag}"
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
        rows, pdf = evaluate_crop_improved(
            crop, trf, tef, trm, tem, ml_models, models_dir, feat_cols=feat_cols
        )
        all_rows.extend(rows)
        all_preds.append(pdf)
        best = min(rows, key=lambda r: r["mae"])
        plot_backtest(pdf, crop, plots_dir / f"backtest_{crop}.png", best_model=best["model"])

    summary = pd.DataFrame(all_rows)
    predictions = pd.concat(all_preds, ignore_index=True)
    best_per_crop = (
        summary.sort_values("mae").groupby("crop", as_index=False).first().rename(columns={"model": "best_model"})
    )
    summary.to_csv(metrics_dir / f"backtest_summary_{file_tag}.csv", index=False)
    best_per_crop.to_csv(metrics_dir / f"best_model_per_crop_{file_tag}.csv", index=False)
    predictions.to_csv(metrics_dir / f"backtest_predictions_{file_tag}.csv", index=False)
    return summary, best_per_crop, predictions
