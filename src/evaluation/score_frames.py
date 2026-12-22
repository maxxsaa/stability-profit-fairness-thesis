"""Saved score files as analysis-ready frames for the secondary scripts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..io_artifacts import load_scores
from .age_bands import assign_age_band

YOUNG_BAND = "under_25"


def enrich(scores: pd.DataFrame) -> pd.DataFrame:
    """Add boolean group columns used across the country / gender / age scripts."""
    out = pd.DataFrame(
        {
            "y": scores["y_true"].to_numpy().astype(int),
            "p": scores["y_score"].to_numpy(dtype=float),
            "s": scores["sensitive"].to_numpy(),
            "amount": scores["amount"].to_numpy(dtype=float),
            "username": scores["username"].astype(str).to_numpy(),
            "age": scores["age"].to_numpy(dtype=float),
            "country": scores["country"].astype(str).to_numpy(),
            "new_customer": scores["new_customer"].astype(bool).to_numpy(),
            "loan_date": pd.to_datetime(scores["loan_date"]).to_numpy(),
        }
    )
    if "interest" in scores.columns:
        out["interest"] = scores["interest"].to_numpy(dtype=float)
    out["female"] = out["s"] == config.GENDER_FEMALE
    out["male"] = out["s"] == config.GENDER_MALE
    out["known"] = out["female"] | out["male"]
    out["band"] = assign_age_band(out["age"].to_numpy())
    out["young"] = out["band"] == YOUNG_BAND
    out["ee"] = out["country"] == "EE"
    out["customer"] = np.where(out["new_customer"], "new", "returning")
    out["country_customer"] = out["country"] + "_" + out["customer"]
    out["clean"] = out["loan_date"] >= np.datetime64(config.GENDER_CLEAN_START)
    return out


def load_window(model: str, window: str) -> pd.DataFrame:
    return enrich(load_scores(model, window))
