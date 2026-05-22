from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def run_trend_eda(df: pd.DataFrame, out_dir: Path) -> Path:
    """Save trend and seasonality plots + summary CSV."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # 1) Price over time per crop
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
    axes = axes.flatten()
    crops = sorted(df["crop"].unique())
    for ax, crop in zip(axes, crops):
        sub = df[df["crop"] == crop]
        ax.plot(sub["date"], sub["price"], linewidth=1.2)
        ax.set_title(crop)
        ax.set_ylabel("Rs/quintal")
        ax.grid(True, alpha=0.3)
    for ax in axes[len(crops) :]:
        ax.set_visible(False)
    fig.suptitle("TN wholesale price trends (monthly mean)", fontsize=12)
    fig.tight_layout()
    trend_path = out_dir / "price_trends_by_crop.png"
    fig.savefig(trend_path, dpi=120)
    plt.close(fig)

    # 2) Boxplot by calendar month
    df["cal_month"] = df["date"].dt.month
    fig, ax = plt.subplots(figsize=(10, 5))
    df.boxplot(column="price", by=["crop", "cal_month"], ax=ax)
    ax.set_title("Price distribution by crop and month")
    ax.set_xlabel("")
    fig.suptitle("")
    fig.tight_layout()
    seasonal_path = out_dir / "seasonal_by_month.png"
    fig.savefig(seasonal_path, dpi=120)
    plt.close(fig)

    # 3) Train vs test split visualization
    if "split" in df.columns:
        fig, ax = plt.subplots(figsize=(11, 4))
        for crop in crops:
            sub = df[df["crop"] == crop]
            train = sub[sub["split"] == "train"]
            test = sub[sub["split"] == "test"]
            ax.plot(train["date"], train["price"], alpha=0.8, label=f"{crop} train" if crop == crops[0] else "")
            ax.plot(test["date"], test["price"], alpha=0.8, linestyle="--")
        ax.axvline(pd.Timestamp("2020-12-31"), color="gray", linestyle=":", label="train end")
        ax.axvline(pd.Timestamp("2021-01-01"), color="black", linestyle=":", label="test start")
        ax.set_title("Train (solid) vs test (dashed) — all crops overlaid")
        ax.set_ylabel("Rs/quintal")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        split_path = out_dir / "train_test_timeline.png"
        fig.savefig(split_path, dpi=120)
        plt.close(fig)

    # Summary stats
    summary = (
        df.groupby("crop")
        .agg(
            n_months=("price", "count"),
            start=("date", "min"),
            end=("date", "max"),
            mean_price=("price", "mean"),
            std_price=("price", "std"),
            min_price=("price", "min"),
            max_price=("price", "max"),
        )
        .reset_index()
    )
    if "split" in df.columns:
        train_n = df[df["split"] == "train"].groupby("crop").size()
        test_n = df[df["split"] == "test"].groupby("crop").size()
        summary["train_months"] = summary["crop"].map(train_n).fillna(0).astype(int)
        summary["test_months"] = summary["crop"].map(test_n).fillna(0).astype(int)

    summary_path = out_dir / "trend_summary.csv"
    summary.to_csv(summary_path, index=False)
    return summary_path
