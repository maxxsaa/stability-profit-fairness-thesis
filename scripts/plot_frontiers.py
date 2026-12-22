#!/usr/bin/env python3
"""Plot fairness-profit frontiers from frontiers_baseline.csv."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402


def main() -> int:
    csv_path = config.ANALYSIS_DIR / "frontiers_baseline.csv"
    if not csv_path.exists():
        print(f"Missing {csv_path}. Run scripts/run_baseline_frontier.py first.")
        return 1

    df = pd.read_csv(csv_path)
    fig_dir = config.ANALYSIS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    y_col = "profit_mean" if "profit_mean" in df.columns else "profit"
    fair_col = (
        "fairness_abs__equal_opportunity"
        if "fairness_abs__equal_opportunity" in df.columns
        else "fairness_abs"
    )

    for model in df["model"].unique():
        sub = df[df["model"] == model]
        fig, ax = plt.subplots(figsize=(7, 5))
        for window, g in sub.groupby("window"):
            g = g.sort_values(fair_col)
            ax.plot(
                g[fair_col],
                g[y_col],
                marker="o",
                label=window,
                linewidth=1.5,
            )
        ax.set_xlabel("|Equal opportunity difference| (gender)")
        ax.set_ylabel("Mean expected utility among accepted loans")
        ax.set_title(f"Fairness–utility frontier — {model}")
        ax.legend(title="window")
        ax.grid(True, alpha=0.3)
        out = fig_dir / f"frontier_{model}.png"
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"Wrote {out}")

    # AUC bar chart by window
    auc = (
        df.groupby(["model", "window"], as_index=False)["auc"]
        .first()
        .pivot(index="window", columns="model", values="auc")
        .reindex(["train", "oot", "covid"])
    )
    fig, ax = plt.subplots(figsize=(6, 4))
    auc.plot(kind="bar", ax=ax)
    ax.set_ylabel("AUC")
    ax.set_title("Discrimination by evaluation window")
    ax.set_ylim(0.5, 1.0)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out = fig_dir / "auc_by_window.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
