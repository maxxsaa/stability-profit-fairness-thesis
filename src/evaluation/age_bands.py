"""Equal opportunity across age bands at a keep rate near 50%.

Age is already a predictor. The gap here is disparity on a feature the model
uses, which is a different claim from gender (held out of the model).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from .frontier import accept_mask_from_scores


def assign_age_band(age: np.ndarray, bands: tuple[tuple[int, int, str], ...] | None = None) -> np.ndarray:
    bands = bands if bands is not None else config.AGE_BANDS
    labels = np.array(["unbanded"] * len(age), dtype=object)
    values = np.asarray(age, dtype=float)
    for lo, hi, name in bands:
        mask = (values >= lo) & (values < hi)
        labels[mask] = name
    return labels


def age_equal_opportunity(
    y_true: np.ndarray,
    y_score: np.ndarray,
    age: np.ndarray,
    *,
    min_goods: int | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Acceptance among non-defaults by age band, at the ~50% keep threshold."""
    min_goods = config.AGE_EO_MIN_GOODS if min_goods is None else min_goods
    y = np.asarray(y_true)
    p = np.asarray(y_score, dtype=float)
    bands = assign_age_band(age)
    # Threshold from the same grid as the pre-specified mid-accept metric.
    # Sensitive codes are unused for the threshold itself; pass a dummy split
    # only if both genders exist. Here we only need the threshold, so compute
    # accept rates directly.
    grid = np.asarray(config.COST_OF_FAIRNESS_THRESHOLD_GRID, dtype=float)
    accept_rate = np.array([(p < t).mean() for t in grid])
    mid = int(np.argmin(np.abs(accept_rate - 0.5)))
    threshold = float(grid[mid])
    accept = accept_mask_from_scores(p, threshold)
    good = y == 0

    rows = []
    rates = []
    for _lo, _hi, name in config.AGE_BANDS:
        in_band = bands == name
        goods = good & in_band
        n_good = int(goods.sum())
        rate = float(accept[goods].mean()) if n_good else float("nan")
        used = n_good >= min_goods and rate == rate
        rows.append(
            {
                "band": name,
                "threshold": threshold,
                "accept_rate": float(accept_rate[mid]),
                "n": int(in_band.sum()),
                "n_good": n_good,
                "accept_rate_among_goods": rate,
                "used_in_gap": used,
            }
        )
        if used:
            rates.append(rate)

    gap = {
        "threshold": threshold,
        "accept_rate": float(accept_rate[mid]),
        "n_bands_used": len(rates),
        "eo_max_min": float(max(rates) - min(rates)) if len(rates) >= 2 else float("nan"),
    }
    return pd.DataFrame(rows), gap
