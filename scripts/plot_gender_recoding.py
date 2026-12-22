#!/usr/bin/env python3
"""Appendix figure: coverage of the Gender field by quarter.

Two panels, both in the greyscale style of the other thesis figures:
  (a) share of borrowers coded female, within each country;
  (b) share coded undefined, within each country.

The point is that the series move together across countries at two dates, so the
composition change cannot be read as a change in the borrower population.

Writes outputs/analysis/figures/gender_recoding_by_quarter.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.raw_io import parse_dates, read_raw_csv  # noqa: E402

ANALYSIS = config.ANALYSIS_DIR
FIG_DIR = ANALYSIS / "figures"

COUNTRIES = ["EE", "FI", "ES"]
COUNTRY_STYLE = {
    "EE": dict(color="#111111", linestyle="-", marker="o"),
    "FI": dict(color="#666666", linestyle="--", marker="s"),
    "ES": dict(color="#B0B0B0", linestyle=":", marker="^"),
}
BREAKS = ("2017-08-08", "2019-07-04")
WINDOWS = {
    "Training": ("2017-06-01", "2019-03-01"),
    "Out of time": ("2019-03-01", "2020-03-01"),
    "COVID": ("2020-03-01", "2020-08-01"),
}

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.color": "#888888",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 160,
    }
)


def quarterly_shares() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = read_raw_csv(
        config.RAW_LOAN_CSV,
        usecols=["LoanDate", "Gender", "Country"],
        low_memory=False,
    )
    df["LoanDate"] = parse_dates(df["LoanDate"])
    df = df[(df["LoanDate"] >= "2015-01-01") & (df["LoanDate"] < "2022-01-01")].copy()
    df["q"] = df["LoanDate"].dt.to_period("Q")

    n = df.pivot_table(index="q", columns="Country", values="Gender", aggfunc="size")
    known = df[df["Gender"].isin([0, 1])]
    female = (known.pivot_table(index="q", columns="Country", values="Gender",
                                aggfunc="mean") * 100).where(n >= 100)
    undefined = (df.assign(u=df["Gender"].eq(2))
                 .pivot_table(index="q", columns="Country", values="u", aggfunc="mean") * 100).where(n >= 100)
    keep = [c for c in COUNTRIES if c in female.columns]
    return female[keep], undefined[keep]


def main() -> None:
    female, undefined = quarterly_shares()
    x = [p.to_timestamp() for p in female.index]

    fig, axes = plt.subplots(2, 1, figsize=(7.4, 6.0), sharex=True)

    for country in female.columns:
        style = COUNTRY_STYLE[country]
        axes[0].plot(x, female[country], lw=1.6, ms=3.2, label=country, **style)
        axes[1].plot(x, undefined[country], lw=1.6, ms=3.2, **style)

    axes[0].set_ylabel("Coded female (%)")
    axes[0].set_ylim(-3, 112)
    axes[0].set_yticks([0, 20, 40, 60, 80, 100])
    axes[0].legend(frameon=False, ncols=3, loc="lower left")
    axes[1].set_ylabel("Coded undefined (%)")
    axes[1].set_ylim(-3, 112)
    axes[1].set_yticks([0, 20, 40, 60, 80, 100])
    axes[1].set_xlabel("Quarter of loan origination")

    edges = sorted({pd.Timestamp(d) for start, end in WINDOWS.values() for d in (start, end)})
    for ax in axes:
        for label, (start, end) in WINDOWS.items():
            ax.axvspan(pd.Timestamp(start), pd.Timestamp(end),
                       color="#999999", alpha=0.12, lw=0)
        for edge in edges:
            ax.axvline(edge, color="#555555", ls=":", lw=1.0, alpha=0.8)
        for brk in BREAKS:
            ax.axvline(pd.Timestamp(brk), color="black", ls="--", lw=0.9, alpha=0.55)

    for label, (start, end) in WINDOWS.items():
        mid = pd.Timestamp(start) + (pd.Timestamp(end) - pd.Timestamp(start)) / 2
        for ax in axes:
            ax.annotate(label, (mid, 110), ha="center", va="top", fontsize=8,
                        color="#333333",
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1.0))
    for ax in axes:
        ax.annotate("8 Aug 2017", (pd.Timestamp("2017-08-12"), 62), fontsize=8)
        ax.annotate("4 Jul 2019", (pd.Timestamp("2019-07-08"), 62), fontsize=8)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / "gender_recoding_by_quarter.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
