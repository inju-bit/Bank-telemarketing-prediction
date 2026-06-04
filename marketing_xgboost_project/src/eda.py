"""
eda.py
======
Exploratory Data Analysis. Generates publication-quality figures saved to
figures/ and prints a short text summary. Run once before modelling.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import config
from data_preprocessing import load_raw

sns.set_theme(style="whitegrid", context="talk")
PALETTE = ["#2E5EAA", "#E07A3F"]


def _save(fig, name: str):
    path = config.FIG_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path.name}")


def plot_target_balance(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 5))
    counts = df["y"].value_counts()
    ax.bar(counts.index, counts.values, color=PALETTE)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 300, f"{v:,}\n({v/len(df)*100:.1f}%)",
                ha="center", va="bottom", fontsize=13)
    ax.set_title("Term-deposit subscription (class imbalance)")
    ax.set_ylabel("Number of clients")
    ax.set_xlabel("Subscribed?")
    _save(fig, "01_target_balance.png")


def plot_subscription_by_category(df: pd.DataFrame, col: str, fname: str):
    rate = (
        df.assign(sub=(df["y"] == "yes").astype(int))
        .groupby(col)["sub"]
        .mean()
        .sort_values(ascending=False)
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(rate.index.astype(str), rate.values * 100, color="#2E5EAA")
    ax.axvline(11.27, color="#E07A3F", ls="--", lw=2, label="Overall 11.3%")
    ax.set_xlabel("Subscription rate (%)")
    ax.set_title(f"Subscription rate by {col}")
    ax.legend()
    _save(fig, fname)


def plot_numeric_distributions(df: pd.DataFrame):
    cols = ["age", "campaign", "euribor3m", "nr.employed"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, c in zip(axes.ravel(), cols):
        for label, color in zip(["no", "yes"], PALETTE):
            sns.kdeplot(df.loc[df["y"] == label, c], ax=ax, fill=True,
                        alpha=0.4, color=color, label=label, warn_singular=False)
        ax.set_title(c)
        ax.legend(title="subscribed")
    fig.suptitle("Numeric feature distributions by outcome", y=1.02)
    fig.tight_layout()
    _save(fig, "05_numeric_distributions.png")


def plot_correlation(df: pd.DataFrame):
    num = df[config.NUMERIC_FEATURES].copy()
    num["subscribed"] = (df["y"] == "yes").astype(int)
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                square=True, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Correlation matrix (numeric features + target)")
    _save(fig, "06_correlation_heatmap.png")


def main():
    print("Running EDA...")
    df = load_raw()

    print("\nDataset summary")
    print("  rows           :", f"{len(df):,}")
    print("  features       :", df.shape[1] - 1)
    print("  subscription   : %.2f%%" % ((df['y'] == 'yes').mean() * 100))
    print("  imbalance ratio: 1 : %.1f" %
          ((df['y'] == 'no').sum() / (df['y'] == 'yes').sum()))

    plot_target_balance(df)
    plot_subscription_by_category(df, "job", "02_rate_by_job.png")
    plot_subscription_by_category(df, "month", "03_rate_by_month.png")
    plot_subscription_by_category(df, "poutcome", "04_rate_by_poutcome.png")
    plot_numeric_distributions(df)
    plot_correlation(df)
    print("\nEDA complete.")


if __name__ == "__main__":
    main()
