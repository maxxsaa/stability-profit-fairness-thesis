"""Load and build the analysis dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config
from .attributes import get_attribute
from .labels import add_default_12m
from .raw_io import parse_dates, read_raw_csv
from .windows import WINDOWS, mask_window


# Columns needed beyond model features for labels / fairness / profit / windows
_EXTRA_COLS = (
    "LoanDate",
    "DefaultDate",
    "Status",
    "ReportAsOfEOD",
    config.GENDER_COL,
    config.USERNAME_COL,
    *config.CASHFLOW_EVAL_COLS,
)


def _usecols() -> list[str]:
    cols = set(config.MODEL_FEATURES) | set(_EXTRA_COLS) | set(config.LEAKAGE_FEATURE_BLOCKLIST)
    return sorted(cols)


def load_raw(path: Path | None = None, *, low_memory: bool = False) -> pd.DataFrame:
    return read_raw_csv(path, usecols=_usecols(), low_memory=low_memory)


def gender_regime(loan_date: pd.Series) -> pd.Series:
    """Label each loan with the recording regime of the Gender field."""
    dates = parse_dates(loan_date)
    regime = pd.Series("sparse", index=loan_date.index, dtype=object)
    regime[dates < config.GENDER_SPARSE_START] = "pre_break"
    regime[dates >= config.GENDER_CLEAN_START] = "clean"
    return regime


def build_analysis_frame(
    raw: pd.DataFrame | None = None,
    *,
    require_gender_01: bool | None = None,
    require_eligible_12m: bool = True,
    post_gdpr_only: bool = True,
) -> pd.DataFrame:
    """Return modelling-ready rows with labels, window tags, and filters applied.

    By default every gender code is kept (config.MAIN_SAMPLE_REQUIRE_KNOWN_GENDER).
    """
    if require_gender_01 is None:
        require_gender_01 = config.MAIN_SAMPLE_REQUIRE_KNOWN_GENDER
    df = load_raw() if raw is None else raw.copy()
    df["LoanDate"] = parse_dates(df["LoanDate"])
    df = add_default_12m(df)

    if post_gdpr_only:
        df = df[df["LoanDate"] >= config.GDPR_CUTOFF]

    attr = get_attribute(config.PRIMARY_ATTRIBUTE)
    if require_gender_01:
        df = df[attr.mask_primary_levels(df)]

    if require_eligible_12m:
        df = df[df["eligible_12m"]]

    # Window flags (a row can belong to at most one of train/oot/covid)
    for name in WINDOWS:
        df[f"is_{name}"] = mask_window(df, name)

    df["gender_known"] = attr.mask_primary_levels(df)
    df["gender_regime"] = gender_regime(df["LoanDate"])
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    return df.reset_index(drop=True)


def save_analysis_frame(df: pd.DataFrame, path: Path | None = None) -> Path:
    config.ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    path = path or (config.ANALYSIS_DIR / "analysis_frame.parquet")
    try:
        df.to_parquet(path, index=False)
    except Exception:
        # Fallback if pyarrow missing
        path = path.with_suffix(".csv")
        df.to_csv(path, index=False)
    return path
