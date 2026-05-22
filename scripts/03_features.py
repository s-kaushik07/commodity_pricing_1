"""
Phase 3: Feature engineering (lags, calendar) on split data.

Outputs:
  data/processed/tn_features.csv
  data/processed/tn_features_train.csv
  data/processed/tn_features_test.csv
"""
from __future__ import annotations

from _bootstrap import bootstrap_src_on_path

bootstrap_src_on_path()

from commodity_pricing.features import build_features, feature_columns  # noqa: E402
from commodity_pricing.paths import load_config, project_root  # noqa: E402
from commodity_pricing.split_data import split_train_test  # noqa: E402


def main() -> None:
    cfg = load_config()
    root = project_root()
    proc = root / cfg["data"]["processed_dir"]
    src = proc / "tn_monthly_split.csv"
    if not src.is_file():
        raise FileNotFoundError(f"Run scripts/02_split.py first. Missing: {src}")

    import pandas as pd

    base = pd.read_csv(src, parse_dates=["date"])
    featured = build_features(base)
    train, test = split_train_test(featured)

    cols = ["date", "crop", "split", "target_price", *feature_columns(), "season"]
    featured = featured[cols]
    train = train[cols]
    test = test[cols]

    for name, frame in {
        "tn_features.csv": featured,
        "tn_features_train.csv": train,
        "tn_features_test.csv": test,
    }.items():
        dest = proc / name
        frame.to_csv(dest, index=False)
        print(f"Wrote {dest} ({len(frame)} rows)")

    print(f"\nFeature columns: {', '.join(feature_columns())}")
    print("Ready for Phase 4: scripts/03_train_eval.py")


if __name__ == "__main__":
    main()
