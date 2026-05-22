from __future__ import annotations

from pathlib import Path

import pandas as pd

from commodity_pricing.features import build_features, feature_columns
from commodity_pricing.split_data import assign_split, split_train_test


def prepare_monthly_pipeline(
    monthly: pd.DataFrame,
    out_dir: Path,
    *,
    train_end: str,
    test_start: str,
    test_end: str,
    suffix: str = "",
) -> dict[str, Path]:
    """Split + features; filenames get suffix e.g. '_imputed'."""
    tag = f"_{suffix}" if suffix else ""
    out_dir.mkdir(parents=True, exist_ok=True)

    split_cfg = {"train_end": train_end, "test_start": test_start, "test_end": test_end}
    labeled = assign_split(monthly, **split_cfg)
    train, test = split_train_test(labeled)

    paths: dict[str, Path] = {}
    for name, frame in {
        f"tn_monthly_split{tag}.csv": labeled,
        f"tn_train{tag}.csv": train,
        f"tn_test{tag}.csv": test,
    }.items():
        p = out_dir / name
        frame.to_csv(p, index=False)
        paths[name] = p

    featured = build_features(labeled)
    tr, te = split_train_test(featured)
    cols = ["date", "crop", "split", "target_price", *feature_columns(), "season"]
    for name, frame in {
        f"tn_features{tag}.csv": featured[cols],
        f"tn_features_train{tag}.csv": tr[cols],
        f"tn_features_test{tag}.csv": te[cols],
    }.items():
        p = out_dir / name
        frame.to_csv(p, index=False)
        paths[name] = p

    return paths
