"""
Phase 2: Time-based train/test split on cleaned monthly data.

Outputs:
  data/processed/tn_monthly_split.csv
  data/processed/tn_train.csv
  data/processed/tn_test.csv
"""
from __future__ import annotations

from pathlib import Path

from _bootstrap import bootstrap_src_on_path

bootstrap_src_on_path()

from commodity_pricing.paths import load_config, project_root  # noqa: E402
from commodity_pricing.split_data import assign_split, split_train_test  # noqa: E402


def main() -> None:
    cfg = load_config()
    root = project_root()
    proc = root / cfg["data"]["processed_dir"]
    src = proc / "tn_monthly_agg.csv"
    if not src.is_file():
        raise FileNotFoundError(f"Run Phase 1 first. Missing: {src}")

    df = __import__("pandas").read_csv(src, parse_dates=["date"])
    split_cfg = cfg["split"]
    labeled = assign_split(
        df,
        train_end=split_cfg["train_end"],
        test_start=split_cfg["test_start"],
        test_end=split_cfg["test_end"],
    )
    train, test = split_train_test(labeled)

    paths = {
        "tn_monthly_split.csv": labeled,
        "tn_train.csv": train,
        "tn_test.csv": test,
    }
    for name, frame in paths.items():
        dest = proc / name
        frame.to_csv(dest, index=False)
        print(f"Wrote {dest} ({len(frame)} rows)")

    print(
        f"\nSplit: train {split_cfg['train_start']} to {split_cfg['train_end']} | "
        f"test {split_cfg['test_start']} to {split_cfg['test_end']}"
    )


if __name__ == "__main__":
    main()
