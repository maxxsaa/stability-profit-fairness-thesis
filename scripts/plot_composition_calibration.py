#!/usr/bin/env python3
"""Composition and calibration figures by window.

Reads composition_by_window.csv and calibration_by_window.csv.
Writes figures/composition_*.png and figures/calibration_*.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402

WINDOW_ORDER = ["train", "oot", "covid"]
COLORS = {"train": "#4C78A8", "oot": "#F58518", "covid": "#54A24B"}


def _ordered(df: pd.DataFrame, col: str = "window") -> pd.DataFrame:
    cat = pd.Categorical(df[col], categories=WINDOW_ORDER, ordered=True)
    out = df.copy()
    out[col] = cat
    return out.sort_values(col)


def plot_composition(comp: pd.DataFrame, fig_dir: Path) -> None:
    comp = _ordered(comp)
    windows = [w for w in WINDOW_ORDER if w in set(comp["window"].astype(str))]
    x = np.arange(len(windows))
    width = 0.35

    # 1) Default rate + gender mix
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axes[0]
    rates = [float(comp.loc[comp["window"] == w, "default_rate"].iloc[0]) for w in windows]
    ax.bar(x, rates, color=[COLORS[w] for w in windows])
    ax.set_xticks(x)
    ax.set_xticklabels(windows)
    ax.set_ylabel("12m default rate")
    ax.set_title("Portfolio default rate by window")
    ax.set_ylim(0, max(rates) * 1.25 if rates else 1)

    ax = axes[1]
    female = [float(comp.loc[comp["window"] == w, "share_female"].iloc[0]) for w in windows]
    male = [float(comp.loc[comp["window"] == w, "share_male"].iloc[0]) for w in windows]
    ax.bar(x - width / 2, male, width, label="male", color="#9e9e9e")
    ax.bar(x + width / 2, female, width, label="female", color="#c44e52")
    ax.set_xticks(x)
    ax.set_xticklabels(windows)
    ax.set_ylabel("Share")
    ax.set_title("Gender mix by window")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)

    fig.tight_layout()
    path = fig_dir / "composition_mix_by_window.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"Wrote {path}")

    # 2) Default rate by gender
    fig, ax = plt.subplots(figsize=(6.5, 4))
    dm = [float(comp.loc[comp["window"] == w, "default_rate_male"].iloc[0]) for w in windows]
    df_ = [float(comp.loc[comp["window"] == w, "default_rate_female"].iloc[0]) for w in windows]
    ax.bar(x - width / 2, dm, width, label="male", color="#9e9e9e")
    ax.bar(x + width / 2, df_, width, label="female", color="#c44e52")
    ax.set_xticks(x)
    ax.set_xticklabels(windows)
    ax.set_ylabel("12m default rate")
    ax.set_title("Default rate by gender × window")
    ax.legend(frameon=False)
    fig.tight_layout()
    path = fig_dir / "composition_default_by_gender.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"Wrote {path}")

    # 3) Country shares (stacked)
    countries = [c for c in ("EE", "FI", "ES") if f"share_country_{c}" in comp.columns]
    if countries:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        bottom = np.zeros(len(windows))
        palette = {"EE": "#4C78A8", "FI": "#F58518", "ES": "#54A24B"}
        for c in countries:
            vals = [
                float(comp.loc[comp["window"] == w, f"share_country_{c}"].iloc[0])
                for w in windows
            ]
            ax.bar(x, vals, bottom=bottom, label=c, color=palette.get(c, None))
            bottom += np.array(vals)
        ax.set_xticks(x)
        ax.set_xticklabels(windows)
        ax.set_ylabel("Share")
        ax.set_title("Country mix by window")
        ax.set_ylim(0, 1)
        ax.legend(frameon=False, ncol=3)
        fig.tight_layout()
        path = fig_dir / "composition_country_mix.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        print(f"Wrote {path}")


def plot_calibration(cal: pd.DataFrame, fig_dir: Path) -> None:
    cal = _ordered(cal)
    for model in ("xgboost", "logistic"):
        sub = cal[cal["model"] == model]
        if sub.empty:
            continue
        windows = [w for w in WINDOW_ORDER if w in set(sub["window"].astype(str))]
        x = np.arange(len(windows))

        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        ax = axes[0]
        mean_p = [float(sub.loc[sub["window"] == w, "mean_score"].iloc[0]) for w in windows]
        mean_y = [float(sub.loc[sub["window"] == w, "mean_y"].iloc[0]) for w in windows]
        ax.plot(x, mean_p, "o-", label="mean predicted PD", color="#4C78A8")
        ax.plot(x, mean_y, "s--", label="observed default rate", color="#c44e52")
        ax.set_xticks(x)
        ax.set_xticklabels(windows)
        ax.set_ylabel("Rate")
        ax.set_title(f"{model}: predicted vs realised")
        ax.legend(frameon=False)

        ax = axes[1]
        gap = [float(sub.loc[sub["window"] == w, "calibration_gap_mean"].iloc[0]) for w in windows]
        ax.bar(x, gap, color=[COLORS[w] for w in windows])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(windows)
        ax.set_ylabel("mean score − default rate")
        ax.set_title(f"{model}: calibration gap")
        fig.tight_layout()
        path = fig_dir / f"calibration_gap_{model}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        print(f"Wrote {path}")

        # Gender-specific gaps
        if "calibration_gap_male" in sub.columns:
            fig, ax = plt.subplots(figsize=(6.5, 4))
            width = 0.35
            gm = [
                float(sub.loc[sub["window"] == w, "calibration_gap_male"].iloc[0])
                for w in windows
            ]
            gf = [
                float(sub.loc[sub["window"] == w, "calibration_gap_female"].iloc[0])
                for w in windows
            ]
            ax.bar(x - width / 2, gm, width, label="male", color="#9e9e9e")
            ax.bar(x + width / 2, gf, width, label="female", color="#c44e52")
            ax.axhline(0, color="black", lw=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels(windows)
            ax.set_ylabel("mean score − default rate")
            ax.set_title(f"{model}: calibration gap by gender")
            ax.legend(frameon=False)
            fig.tight_layout()
            path = fig_dir / f"calibration_gap_by_gender_{model}.png"
            fig.savefig(path, dpi=160)
            plt.close(fig)
            print(f"Wrote {path}")


def main() -> int:
    fig_dir = config.ANALYSIS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    comp_path = config.ANALYSIS_DIR / "composition_by_window.csv"
    cal_path = config.ANALYSIS_DIR / "calibration_by_window.csv"
    if not comp_path.exists() or not cal_path.exists():
        print("Missing composition/calibration CSVs. Run run_composition_decomposition.py first.")
        return 1

    comp = pd.read_csv(comp_path)
    cal = pd.read_csv(cal_path)
    plot_composition(comp, fig_dir)
    plot_calibration(cal, fig_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
