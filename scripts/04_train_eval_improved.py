"""
Improved backtest (v2):
  - ML without year feature
  - Validation slice 2018-2020 for early stopping (XGB/LGBM)
  - Stronger regularization
  - blend_naive + ML models

Reads same tn_features_train/test unless you rebuilt from imputed data.
"""
from __future__ import annotations

from _bootstrap import bootstrap_src_on_path

bootstrap_src_on_path()

import pandas as pd

from commodity_pricing.paths import load_config, project_root  # noqa: E402
from commodity_pricing.train_eval_improved import run_improved_backtest  # noqa: E402


def main() -> None:
    cfg = load_config()
    root = project_root()
    proc = root / cfg["data"]["processed_dir"]

    train_feat = pd.read_csv(proc / "tn_features_train.csv", parse_dates=["date"])
    test_feat = pd.read_csv(proc / "tn_features_test.csv", parse_dates=["date"])
    train_monthly = pd.read_csv(proc / "tn_train.csv", parse_dates=["date"])
    test_monthly = pd.read_csv(proc / "tn_test.csv", parse_dates=["date"])

    summary, best, _pred = run_improved_backtest(
        crops=cfg["crops"],
        train_feat=train_feat,
        test_feat=test_feat,
        train_monthly=train_monthly,
        test_monthly=test_monthly,
        artifacts_root=root / "artifacts",
        ml_models=cfg["models"]["ml"],
    )

    print("\n=== Improved backtest v2 (2021-2024) ===")
    print(summary.to_string(index=False))
    print("\n=== Best per crop (v2) ===")
    print(best.to_string(index=False))


if __name__ == "__main__":
    main()
