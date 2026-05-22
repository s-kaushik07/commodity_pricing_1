from __future__ import annotations

import numpy as np
import pandas as pd

LAG_MONTHS = (1, 2, 3, 6, 12)
ROLL_WINDOWS = (3, 6, 12)
SEASON_CATEGORIES = ["Kharif", "Rabi", "Summer"]


def season_from_month(month: int) -> str:
    if month in (6, 7, 8, 9, 10):
        return "Kharif"
    if month in (11, 12, 1, 2, 3):
        return "Rabi"
    return "Summer"


def build_features(
    df: pd.DataFrame,
    *,
    price_col: str = "price",
    crop_col: str = "crop",
    date_col: str = "date",
) -> pd.DataFrame:
    """Lag and calendar features per crop; drops rows with missing core lags."""
    parts: list[pd.DataFrame] = []

    for crop, grp in df.groupby(crop_col, sort=True):
        g = grp.sort_values(date_col).copy()
        p = g[price_col].astype(float)

        g["year"] = g[date_col].dt.year
        g["month"] = g[date_col].dt.month
        g["quarter"] = g[date_col].dt.quarter
        g["season"] = g["month"].map(season_from_month)
        g["month_sin"] = np.sin(2 * np.pi * g["month"] / 12)
        g["month_cos"] = np.cos(2 * np.pi * g["month"] / 12)
        g["time_idx"] = np.arange(len(g), dtype=int)

        # Lagged differences (using shift(1) or shifting the difference)
        g["price_diff_1"] = (p - g["price_lag_1"]).shift(1)
        g["price_diff_3"] = (p - g["price_lag_3"]).shift(1)
        g["price_diff_6"] = (p - g["price_lag_6"]).shift(1)
        g["price_diff_12"] = (p - g["price_lag_12"]).shift(1)

        g["price_pct_change_1"] = np.where(
            g["price_lag_1"] > 0,
            (p - g["price_lag_1"]) / g["price_lag_1"],
            np.nan,
        )
        g["price_pct_change_1"] = g["price_pct_change_1"].shift(1)

        g["price_pct_change_12"] = np.where(
            g["price_lag_12"] > 0,
            (p - g["price_lag_12"]) / g["price_lag_12"],
            np.nan,
        )
        g["price_pct_change_12"] = g["price_pct_change_12"].shift(1)

        g["roll_mean_3"] = p.shift(1).rolling(3, min_periods=1).mean()
        g["roll_mean_6"] = p.shift(1).rolling(6, min_periods=3).mean()
        g["roll_mean_12"] = p.shift(1).rolling(12, min_periods=3).mean()
        g["roll_std_6"] = p.shift(1).rolling(6, min_periods=3).std()
        g["roll_std_12"] = p.shift(1).rolling(12, min_periods=3).std()

        lag12 = p.shift(12)
        g["price_yoy"] = np.where(lag12 > 0, p / lag12 - 1.0, np.nan)
        g["price_yoy"] = g["price_yoy"].shift(1)

        season_dummies = pd.get_dummies(g["season"], prefix="season")
        for category in SEASON_CATEGORIES:
            col = f"season_{category}"
            if col not in season_dummies.columns:
                season_dummies[col] = 0
        g = pd.concat([g, season_dummies], axis=1)

        g["target_price"] = p
        parts.append(g)

    out = pd.concat(parts, ignore_index=True)
    required = ["price_lag_1", "price_lag_12", "roll_mean_12"]
    out = out.dropna(subset=required).reset_index(drop=True)
    return out


def feature_columns() -> list[str]:
    return [
        "year",
        "month",
        "quarter",
        "month_sin",
        "month_cos",
        "time_idx",
        "price_lag_1",
        "price_lag_2",
        "price_lag_3",
        "price_lag_6",
        "price_lag_12",
        "price_diff_1",
        "price_diff_3",
        "price_diff_6",
        "price_diff_12",
        "price_pct_change_1",
        "price_pct_change_12",
        "roll_mean_3",
        "roll_mean_6",
        "roll_mean_12",
        "roll_std_6",
        "roll_std_12",
        "price_yoy",
        "season_Kharif",
        "season_Rabi",
        "season_Summer",
    ]


def ml_feature_columns(include_global: bool = False) -> list[str]:
    """Features for ML — excludes year and time_idx to reduce train/test year leakage and extrapolation issues."""
    cols = [c for c in feature_columns() if c not in ("year", "time_idx")]
    if include_global:
        from commodity_pricing.load_global import global_feature_columns

        cols = cols + global_feature_columns()
    return cols
