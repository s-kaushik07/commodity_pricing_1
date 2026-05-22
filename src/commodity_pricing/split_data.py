from __future__ import annotations

import pandas as pd


def assign_split(
    df: pd.DataFrame,
    *,
    date_col: str = "date",
    train_end: str,
    test_start: str,
    test_end: str,
) -> pd.DataFrame:
    """Add time-based split column: train | test | holdout (outside range)."""
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    train_end_ts = pd.Timestamp(train_end)
    test_start_ts = pd.Timestamp(test_start)
    test_end_ts = pd.Timestamp(test_end)

    def _label(d: pd.Timestamp) -> str:
        if d <= train_end_ts:
            return "train"
        if test_start_ts <= d <= test_end_ts:
            return "test"
        return "holdout"

    out["split"] = out[date_col].map(_label)
    return out


def split_train_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = df[df["split"] == "train"].copy()
    test = df[df["split"] == "test"].copy()
    return train, test
