#!/usr/bin/env python3
"""Smoke-check that the Bondora raw file is present and basically usable."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    COVID_END,
    COVID_START,
    GDPR_CUTOFF,
    GENDER_FEMALE,
    GENDER_MALE,
    RAW_LOAN_CSV,
    TRAIN_END,
    TRAIN_START,
)
from src.labels import add_default_12m  # noqa: E402
from src.raw_io import parse_dates, read_raw_csv  # noqa: E402


def main() -> int:
    print(f"Looking for: {RAW_LOAN_CSV}")
    if not RAW_LOAN_CSV.exists():
        print(
            "FAIL: raw CSV not found. Place LoanData_Bondora.csv under data/ "
            "or set BONDORA_DATA_DIR."
        )
        return 1

    size_mb = RAW_LOAN_CSV.stat().st_size / (1024 * 1024)
    print(f"OK: file exists ({size_mb:.1f} MB)")

    usecols = [
        "LoanDate",
        "DefaultDate",
        "Gender",
        "Age",
        "Status",
        "Country",
        "ReportAsOfEOD",
    ]
    df = read_raw_csv(RAW_LOAN_CSV, usecols=usecols, low_memory=False)
    print(f"OK: loaded {len(df):,} rows")

    df["LoanDate"] = parse_dates(df["LoanDate"])
    df = add_default_12m(df)

    print(f"LoanDate range: {df['LoanDate'].min().date()} → {df['LoanDate'].max().date()}")
    print(f"Gender value counts:\n{df['Gender'].value_counts(dropna=False).to_string()}")

    post = df["LoanDate"] >= GDPR_CUTOFF
    gender_ok = df["Gender"].isin([GENDER_MALE, GENDER_FEMALE])
    print(f"Post-{GDPR_CUTOFF} rows: {post.sum():,}")
    print(f"Post-cut Gender in {{0,1}}: {(post & gender_ok).sum():,} "
          f"({100 * (post & gender_ok).sum() / max(post.sum(), 1):.1f}%)")

    train = (df["LoanDate"] >= TRAIN_START) & (df["LoanDate"] < TRAIN_END) & gender_ok
    covid = (df["LoanDate"] >= COVID_START) & (df["LoanDate"] < COVID_END) & gender_ok
    print(f"Train window Gender 0/1: {train.sum():,}")
    print(
        f"COVID window Gender 0/1: {covid.sum():,} | "
        f"12m-eligible: {(covid & df['eligible_12m']).sum():,} | "
        f"12m default rate (eligible): "
        f"{df.loc[covid & df['eligible_12m'], 'default_12m'].mean():.3f}"
    )

    print("SMOKE CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
