#!/usr/bin/env python3
"""Diagnose recording breaks in the Bondora `Gender` field.

Writes the quarterly gender-coverage table and figure under
outputs/analysis/diagnostics/ and copies the table to thesis_tables/.

It does not refit any model: the point is that the protected attribute changes
meaning at two dates, in every country at once, which is what makes cross-window
gender comparisons fragile.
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

OUT = config.ANALYSIS_DIR / "diagnostics"
OUT.mkdir(parents=True, exist_ok=True)
TABLE_CSV = config.ANALYSIS_DIR / "thesis_tables"
TABLE_CSV.mkdir(parents=True, exist_ok=True)


def main() -> None:
    df = read_raw_csv(
        config.RAW_LOAN_CSV,
        usecols=["LoanDate", "Gender", "Country", "Amount"],
        low_memory=False,
    )
    df["LoanDate"] = parse_dates(df["LoanDate"])
    df = df[df["LoanDate"] >= "2017-01-01"].copy()
    df["q"] = df["LoanDate"].dt.to_period("Q")

    main_rows = df[df["Gender"].isin([0, 1])]
    n = df.pivot_table(index="q", columns="Country", values="Gender", aggfunc="size")
    female = (main_rows.pivot_table(index="q", columns="Country", values="Gender",
                                    aggfunc="mean") * 100).where(n >= 100)
    undef = (df.assign(u=df["Gender"].eq(2))
             .pivot_table(index="q", columns="Country", values="u", aggfunc="mean") * 100).where(n >= 100)
    amount = df.pivot_table(index="q", columns="Country", values="Amount",
                            aggfunc="median").where(n >= 100)

    tab = pd.concat({"female_pct": female, "undefined_pct": undef,
                     "median_amount": amount}, axis=1).round(2)
    tab.to_csv(OUT / "table_gender_recoding_by_quarter.csv")
    print(tab.to_string())

    long_rows = []
    for quarter in female.index:
        for country in ("EE", "FI", "ES"):
            long_rows.append(
                {
                    "quarter": str(quarter),
                    "country": country,
                    "female_pct": round(float(female[country].get(quarter, float("nan"))), 2),
                    "undefined_pct": round(float(undef[country].get(quarter, float("nan"))), 2),
                    "median_amount": round(float(amount[country].get(quarter, float("nan"))), 0),
                }
            )
    long = pd.DataFrame(long_rows).dropna(subset=["female_pct"])
    long.to_csv(TABLE_CSV / "table12_gender_shares.csv", index=False)
    print(f"saved {TABLE_CSV / 'table12_gender_shares.csv'}")

    x = [p.to_timestamp() for p in female.index]
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for c, colour in zip(["EE", "FI", "ES"], ["#1f4e79", "#2e75b6", "#c00000"]):
        axes[0].plot(x, female[c], marker="o", ms=3.5, lw=1.6, label=c, color=colour)
        axes[1].plot(x, amount[c], marker="o", ms=3.5, lw=1.6, color=colour)
    axes[0].set_ylabel("female borrowers (%)")
    axes[0].set_ylim(-3, 100)
    axes[0].legend(frameon=False, ncols=3)
    axes[0].set_title("The gender field changes regime, in every country at once",
                      fontsize=12, loc="left")
    axes[1].set_ylabel("median loan (EUR)")
    axes[1].set_title("Product mix breaks at the same quarters", fontsize=11, loc="left")
    axes[1].set_xlabel("loan origination quarter")

    windows = {"train 17-06 to 19-03": ("2017-06-01", "2019-03-01"),
               "oot 19-03 to 20-03": ("2019-03-01", "2020-03-01"),
               "covid 20-03 to 20-08": ("2020-03-01", "2020-08-01")}
    for ax in axes:
        for label, (start, end) in windows.items():
            ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="#999999",
                       alpha=0.12, lw=0)
        for brk in (config.GENDER_SPARSE_START, config.GENDER_CLEAN_START):
            ax.axvline(pd.Timestamp(brk), color="black", ls="--", lw=1, alpha=0.6)
    for label, (start, _) in windows.items():
        axes[0].annotate(label, (pd.Timestamp(start), 96), fontsize=7.5,
                         ha="left", va="top", color="#333333")
    axes[0].annotate("break 8 Aug 2017", (pd.Timestamp("2017-08-12"), 60), fontsize=8)
    axes[0].annotate("break 4 Jul 2019", (pd.Timestamp("2019-07-08"), 60), fontsize=8)

    fig.tight_layout()
    path = OUT / "figure_gender_recoding.png"
    fig.savefig(path, dpi=160)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
