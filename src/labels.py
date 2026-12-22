"""Label construction: 12-month default and eligibility."""

from __future__ import annotations

import pandas as pd

from . import config
from .raw_io import parse_dates


def add_default_12m(
    df: pd.DataFrame,
    *,
    loan_date_col: str = "LoanDate",
    default_date_col: str = "DefaultDate",
    report_as_of: str = config.REPORT_AS_OF,
    horizon_days: int = config.DEFAULT_HORIZON_DAYS,
) -> pd.DataFrame:
    """Add eligible_12m and default_12m columns (does not drop rows)."""
    out = df.copy()
    report = pd.Timestamp(report_as_of)
    loan_date = parse_dates(out[loan_date_col])
    default_date = parse_dates(out[default_date_col])

    obs_days = (report - loan_date).dt.days
    out["eligible_12m"] = obs_days >= horizon_days
    time_to_default = (default_date - loan_date).dt.days
    out["default_12m"] = (
        out["eligible_12m"]
        & default_date.notna()
        & (time_to_default >= 0)
        & (time_to_default <= horizon_days)
    ).astype(int)
    return out
