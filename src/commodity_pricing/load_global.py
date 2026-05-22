from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

MONTH_COLS = {
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "aug": 8,
    "sept": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
    "jan": 1,
    "feb": 2,
    "march": 3,
}


def _coerce_price(v: object) -> float | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (int, float)):
        return float(v) if float(v) > 0 else None
    s = str(v).strip().lower()
    if s in {"", "-", "nr", "na"}:
        return None
    try:
        return float(str(v).replace(",", ""))
    except ValueError:
        return None


def _parse_year_label(label: str) -> tuple[int, int] | None:
    m = re.match(r"(\d{4})-(\d{2})", str(label).strip())
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.match(r"(\d{4})", str(label).strip())
    if m:
        y = int(m.group(1))
        return y, y
    return None


def load_global_monthly_simple(path: Path, sheet: str, crop: str, unit: str) -> pd.DataFrame:
    """Sheets with Month + Price columns."""
    df = pd.read_excel(path, sheet_name=sheet)
    if str(df.iloc[0, 0]).lower().startswith("month"):
        df = df.iloc[1:].reset_index(drop=True)
    dates = pd.to_datetime(df.iloc[:, 0], errors="coerce")
    prices = df.iloc[:, 1].map(_coerce_price)
    out = pd.DataFrame({"date": dates, "price_raw": prices})
    out = out.dropna(subset=["date", "price_raw"])
    out["crop"] = crop
    out["price"] = _normalize_unit(out["price_raw"].values, unit)
    return out[["date", "crop", "price", "price_raw"]]


def _normalize_unit(prices: np.ndarray, unit: str) -> np.ndarray:
    u = unit.lower()
    if "tonne" in u or "ton" in u:
        return prices / 10.0  # to quintal approx
    if "kg" in u:
        return prices * 100.0  # per kg -> per quintal
    return prices


def load_global_wheat_wide(path: Path, sheet: str = "Wheat") -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet, header=None)
    header_row = df.iloc[0].tolist()
    month_cols: list[tuple[int, int]] = []
    for j, h in enumerate(header_row):
        if j == 0:
            continue
        htxt = str(h).lower() if pd.notna(h) else ""
        for key, mnum in MONTH_COLS.items():
            if key in htxt:
                month_cols.append((j, mnum))
                break
    if not month_cols:
        return pd.DataFrame(columns=["date", "crop", "price", "price_raw"])
    rows: list[dict] = []
    for i in range(1, len(df)):
        yr = _parse_year_label(str(df.iloc[i, 0]))
        if not yr:
            continue
        y0, y1 = yr
        for col_j, month in month_cols:
            val = _coerce_price(df.iloc[i, col_j])
            if val is None:
                continue
            year = y0 if month >= 4 else y1
            rows.append(
                {
                    "date": pd.Timestamp(year=year, month=month, day=1),
                    "crop": "Wheat",
                    "price": val,
                    "price_raw": val,
                }
            )
    return pd.DataFrame(rows)


def _quarter_to_months(q_label: str) -> list[pd.Timestamp]:
    m = re.match(r"(\d{4})\s*Q\s*(\d)", str(q_label).strip(), re.I)
    if not m:
        m = re.match(r"(\d{4})Q(\d)", str(q_label).strip(), re.I)
    if not m:
        return []
    year, q = int(m.group(1)), int(m.group(2))
    start_month = {1: 1, 2: 4, 3: 7, 4: 10}.get(q, 1)
    return [pd.Timestamp(year=year, month=start_month + k, day=1) for k in range(3)]


def load_global_quarterly_raw(path: Path, crop_map: dict[str, tuple[int, int]]) -> pd.DataFrame:
    """
    crop_map: crop name -> (india_col, world_col) in RAW sheet.
    """
    df = pd.read_excel(path, sheet_name="RAW", header=None)
    rows: list[dict] = []
    for i in range(3, len(df)):
        q = df.iloc[i, 0]
        if pd.isna(q):
            continue
        months = _quarter_to_months(str(q))
        if not months:
            continue
        for crop, (ci, wi) in crop_map.items():
            pi = _coerce_price(df.iloc[i, ci])
            pw = _coerce_price(df.iloc[i, wi]) if wi is not None else None
            for dt in months:
                rows.append(
                    {
                        "date": dt,
                        "crop": crop,
                        "global_india": pi,
                        "global_world": pw,
                    }
                )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return (
        out.groupby(["date", "crop"], as_index=False)
        .agg(global_india=("global_india", "mean"), global_world=("global_world", "mean"))
        .sort_values(["crop", "date"])
    )


def _raw_crop_column_map(workbook: Path) -> dict[str, tuple[int, int]]:
    raw = pd.read_excel(workbook, sheet_name="RAW", header=None)
    hdr = raw.iloc[1].astype(str).tolist()
    crop_cols: dict[str, tuple[int, int]] = {}
    for j, name in enumerate(hdr):
        n = str(name).lower()
        if "paddy" in n or "rice" in n:
            crop_cols["Rice"] = (j, j + 1)
        elif "maize" in n:
            crop_cols["Maize"] = (j, j + 1)
        elif "cotton" in n:
            crop_cols["Cotton"] = (j, j + 1)
        elif "gram" in n:
            crop_cols["Gram"] = (j, j + 1)
        elif "wheat" in n:
            crop_cols["Wheat"] = (j, j + 1)
    return crop_cols


def build_global_monthly_prices(workbook: Path) -> pd.DataFrame:
    """Combine monthly + quarterly global reference prices."""
    monthly_parts: list[pd.DataFrame] = []
    loaders = (
        load_global_monthly_simple(workbook, "Rice", "Rice", "tonne"),
        load_global_wheat_wide(workbook),
        load_global_monthly_simple(workbook, "Maize (Corn)", "Maize", "quintal"),
        load_global_monthly_simple(workbook, "Cotton", "Cotton", "per_kg"),
    )
    for part in loaders:
        if part.empty:
            continue
        p = part.rename(columns={"price": "global_india"})[
            ["date", "crop", "global_india"]
        ]
        monthly_parts.append(p)
    if not monthly_parts:
        return pd.DataFrame(columns=["date", "crop", "global_india", "global_world", "global_spread"])

    monthly = pd.concat(monthly_parts, ignore_index=True)
    q = load_global_quarterly_raw(workbook, _raw_crop_column_map(workbook))

    if not q.empty:
        monthly = monthly.merge(q, on=["date", "crop"], how="outer", suffixes=("_mon", ""))
        if "global_india_mon" in monthly.columns:
            monthly["global_india"] = monthly["global_india_mon"].combine_first(monthly["global_india"])
            monthly = monthly.drop(columns=["global_india_mon"])
        if "global_world_mon" in monthly.columns:
            monthly["global_world"] = monthly["global_world_mon"].combine_first(monthly["global_world"])
            monthly = monthly.drop(columns=["global_world_mon"])

    monthly = monthly.sort_values(["crop", "date"]).reset_index(drop=True)
    monthly["global_spread"] = monthly["global_india"] - monthly["global_world"]
    return monthly


def merge_global_into_features(
    features: pd.DataFrame,
    global_prices: pd.DataFrame,
) -> pd.DataFrame:
    out = features.copy()
    out["date"] = pd.to_datetime(out["date"])
    g = global_prices.copy()
    g["date"] = pd.to_datetime(g["date"])
    merged = out.merge(g, on=["date", "crop"], how="left")
    for col in ("global_india", "global_world", "global_spread"):
        if col in merged.columns:
            merged[col] = merged.groupby("crop")[col].transform(
                lambda s: s.interpolate(method="linear").ffill().bfill()
            )
    return merged


def global_feature_columns() -> list[str]:
    return ["global_india", "global_world", "global_spread"]
