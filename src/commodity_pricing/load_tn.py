from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from commodity_pricing.paths import load_config, project_root

MONTH_MAP = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

INVALID_PRICE = {"", "-", "nr", "na", "n/a", "nan"}


def _normalize_month(label: str) -> int | None:
    key = label.strip().lower()
    key = key.replace("ui", "u")  # JuIy -> July
    return MONTH_MAP.get(key)


def _coerce_price(value: object) -> float | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        return v if v > 0 else None
    s = str(value).strip().lower()
    if s in INVALID_PRICE:
        return None
    s = s.replace(",", "")
    try:
        v = float(s)
        return v if v > 0 else None
    except ValueError:
        return None


def _detect_retail_start(df: pd.DataFrame) -> int:
    for c in range(df.shape[1]):
        cell = df.iloc[0, c]
        if isinstance(cell, str) and "retail" in cell.lower():
            return c
    return df.shape[1]


def _parse_unit_label(df: pd.DataFrame) -> str:
    text = str(df.iloc[1, 0]) if pd.notna(df.iloc[1, 0]) else ""
    return text.strip()


def _price_to_quintal(price: float, unit_label: str) -> float:
    lower = unit_label.lower()
    if "15kg" in lower or "15 kg" in lower:
        return price * (100.0 / 15.0)
    if "per kg" in lower or "per k g" in lower:
        return price * 100.0
    if "100 nos" in lower:
        return price  # count-based; leave as-is, noted in unit
    return price


def parse_tn_crop_sheet(df: pd.DataFrame, crop: str, sheet_name: str) -> pd.DataFrame:
    """Parse a TN wholesale price block from a per-crop Excel sheet."""
    retail_start = _detect_retail_start(df)
    unit_label = _parse_unit_label(df)

    markets: list[tuple[int, str]] = []
    for c in range(1, retail_start):
        name = df.iloc[3, c]
        if pd.isna(name):
            continue
        markets.append((c, str(name).strip()))

    if not markets:
        for c in range(1, retail_start):
            markets.append((c, f"column_{c}"))

    rows: list[dict] = []
    current_year: int | None = None

    for i in range(4, len(df)):
        cell = df.iloc[i, 0]
        if pd.isna(cell):
            continue
        label = str(cell).strip()

        if re.fullmatch(r"20\d{2}|19\d{2}", label):
            current_year = int(label)
            continue

        month = _normalize_month(label)
        if month is None or current_year is None:
            continue

        date = pd.Timestamp(year=current_year, month=month, day=1)

        for col_idx, market in markets:
            raw = _coerce_price(df.iloc[i, col_idx])
            if raw is None:
                continue
            price_quintal = _price_to_quintal(raw, unit_label)
            rows.append(
                {
                    "date": date,
                    "crop": crop,
                    "sheet": sheet_name,
                    "market": market,
                    "price_raw": raw,
                    "price": price_quintal,
                    "price_unit_sheet": unit_label,
                    "price_unit": "Rs_per_quintal",
                    "source": "tn_wholesale",
                }
            )

    return pd.DataFrame(rows)


def load_seasonwise_averages(path: Path, crops: list[str]) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Seasonwise Average")
    id_cols = ["Year", "Season"]
    available = [c for c in crops if c in df.columns]
    long = df[id_cols + available].melt(
        id_vars=id_cols,
        value_vars=available,
        var_name="crop",
        value_name="price",
    )
    long = long.dropna(subset=["price"])
    long["date"] = pd.to_datetime(
        long["Year"].astype(int).astype(str)
        + "-"
        + long["Season"].map(
            {"Kharif": "08", "Rabi": "02", "Summer": "05"}
        ).fillna("06")
        + "-01"
    )
    long["source"] = "tn_seasonwise_avg"
    long["market"] = "Tamil Nadu"
    long["price_unit"] = "Rs_per_quintal"
    return long[
        ["date", "crop", "Year", "Season", "market", "price", "price_unit", "source"]
    ].sort_values(["crop", "date"])


def aggregate_monthly(market_df: pd.DataFrame) -> pd.DataFrame:
    agg = (
        market_df.groupby(["date", "crop"], as_index=False)
        .agg(
            price=("price", "mean"),
            price_min=("price", "min"),
            price_max=("price", "max"),
            n_markets=("market", "nunique"),
        )
        .sort_values(["crop", "date"])
    )
    agg["source"] = "tn_wholesale_agg"
    agg["market"] = "TN_mean"
    agg["price_unit"] = "Rs_per_quintal"
    return agg


def build_tn_monthly_prices(
    workbook: Path,
    crops: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    market_frames: list[pd.DataFrame] = []

    for crop, sheet in crops.items():
        raw = pd.read_excel(workbook, sheet_name=sheet, header=None)
        parsed = parse_tn_crop_sheet(raw, crop=crop, sheet_name=sheet)
        if parsed.empty:
            raise ValueError(f"No rows parsed for crop={crop} sheet={sheet}")
        market_frames.append(parsed)

    market_df = pd.concat(market_frames, ignore_index=True)
    market_df = market_df.sort_values(["crop", "date", "market"]).reset_index(drop=True)

    agg_df = aggregate_monthly(market_df)
    seasonal_df = load_seasonwise_averages(workbook, list(crops.keys()))
    return market_df, agg_df, seasonal_df


def write_quality_report(
    agg_df: pd.DataFrame,
    out_path: Path,
    train_end: str,
    test_end: str,
) -> None:
    lines = ["TN monthly aggregate — data quality", "=" * 40]
    for crop in sorted(agg_df["crop"].unique()):
        sub = agg_df[agg_df["crop"] == crop]
        lines.append(f"\n{crop}:")
        lines.append(f"  rows: {len(sub)}")
        lines.append(f"  dates: {sub['date'].min().date()} to {sub['date'].max().date()}")
        lines.append(f"  years: {sub['date'].dt.year.nunique()}")
        train = sub[sub["date"] <= train_end]
        test = sub[(sub["date"] > train_end) & (sub["date"] <= test_end)]
        lines.append(f"  train rows (<= {train_end[:4]}): {len(train)}")
        lines.append(f"  test rows (2021-{test_end[:4]}): {len(test)}")
    out_path.write_text("\n".join(lines), encoding="utf-8")
