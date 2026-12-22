"""Cost-of-fairness helpers: pick frontier points at target |fairness| levels."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from .. import config
from .frontier import evaluate_frontier


def frontier_from_scores_frame(
    scores: pd.DataFrame,
    *,
    thresholds: Sequence[float] | None = None,
    profit_metric_params: dict | None = None,
) -> pd.DataFrame:
    return evaluate_frontier(
        y_true=scores["y_true"].to_numpy(),
        y_score=scores["y_score"].to_numpy(),
        sensitive=scores["sensitive"].to_numpy(),
        amount=scores["amount"].to_numpy(),
        thresholds=thresholds or config.COST_OF_FAIRNESS_THRESHOLD_GRID,
        profit_metric_params=profit_metric_params,
    )


def select_at_fairness_target(
    frontier: pd.DataFrame,
    target_abs: float,
    *,
    fairness_col: str = "fairness_abs",
    profit_col: str = "profit_mean",
    min_accept_rate: float | None = None,
) -> dict:
    """Among points with |fairness| <= target (and optional min accept rate),
    pick the best profit_mean.

    If none satisfy the constraints, fall back to the feasible subset relaxing
    fairness first (min |fairness| among volume-feasible), else global fallback.
    """
    f = frontier.copy()
    if fairness_col not in f.columns:
        raise KeyError(fairness_col)

    volume = f if min_accept_rate is None else f[f["accept_rate"] >= min_accept_rate]
    if volume.empty:
        volume = f

    feasible = volume[volume[fairness_col] <= target_abs]
    if len(feasible):
        row = feasible.loc[feasible[profit_col].idxmax()]
        ok = True
    else:
        row = volume.loc[volume[fairness_col].idxmin()]
        ok = False

    best = volume.loc[volume[profit_col].idxmax()]
    profit_at = float(row[profit_col])
    profit_best = float(best[profit_col])
    cost = profit_best - profit_at
    # Scale-free companion when utilities can be negative: cost / |best|
    denom = abs(profit_best)
    cost_pct = float(100.0 * cost / denom) if denom > 1e-9 else float("nan")

    out = {
        "target_fairness_abs": target_abs,
        "min_accept_rate": min_accept_rate,
        "feasible": ok,
        "threshold": float(row["threshold"]),
        "accept_rate": float(row["accept_rate"]),
        "n_accepted": int(row["n_accepted"]),
        "fairness_abs": float(row[fairness_col]),
        "profit_mean": profit_at,
        "profit_total": float(row.get("profit_total", row.get("profit", np.nan))),
        "best_profit_mean": profit_best,
        "best_threshold": float(best["threshold"]),
        "best_fairness_abs": float(best[fairness_col]),
        "best_accept_rate": float(best["accept_rate"]),
        "cost_of_fairness_mean": cost,
        "cost_of_fairness_pct_abs_best": cost_pct,
        "auc": float(row["auc"]),
    }
    if "accepted_default_rate" in row.index:
        out["accepted_default_rate"] = float(row["accepted_default_rate"])
    if "mean_amount_accepted" in row.index:
        out["mean_amount_accepted"] = float(row["mean_amount_accepted"])
    return out
