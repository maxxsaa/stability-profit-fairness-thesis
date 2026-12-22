"""Point metrics used by the cluster bootstrap.

These match `evaluate_frontier` + `select_at_fairness_target` on the dense
cost-of-fairness threshold grid: AUC, |EOD| at the keep rate closest to 50%,
and cost of fairness at the pre-specified |EOD| targets under that floor.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .. import config
from ..metrics import get_profit_metric
from .cost_of_fairness import select_at_fairness_target
from .frontier import evaluate_frontier


def _cof_key(target: float, floor: float, suffix: str) -> str:
    return f"cof_{target:.2f}_acc{int(round(floor * 100))}_{suffix}"


def point_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    sensitive: np.ndarray,
    amount: np.ndarray,
    *,
    thresholds: tuple[float, ...] | None = None,
    cof_specs: tuple[tuple[float, float], ...] | None = None,
) -> dict:
    """Return the pre-specified metrics for one scored sample."""
    y = np.asarray(y_true)
    p = np.asarray(y_score, dtype=float)
    s = np.asarray(sensitive)
    a = np.asarray(amount, dtype=float)
    thresholds_arr = np.asarray(
        thresholds if thresholds is not None else config.COST_OF_FAIRNESS_THRESHOLD_GRID,
        dtype=float,
    )
    specs = cof_specs if cof_specs is not None else config.CLUSTER_COF_SPECS

    out: dict = {
        "n": int(len(y)),
        "auc": float("nan"),
        "mid_threshold": float("nan"),
        "mid_accept_rate": float("nan"),
        "mid_eod_abs": float("nan"),
        "mid_eod_signed": float("nan"),
    }
    for target, floor in specs:
        out[_cof_key(target, floor, "cost")] = float("nan")
        out[_cof_key(target, floor, "feasible")] = False

    if len(y) == 0 or np.unique(y).size < 2:
        return out

    try:
        out["auc"] = float(roc_auc_score(y, p))
    except ValueError:
        out["auc"] = float("nan")

    profit = get_profit_metric(config.PRIMARY_PROFIT_METRIC)
    u = profit.per_loan_utility(p, a)
    accept = p[:, None] < thresholds_arr[None, :]
    accept_rate = accept.mean(axis=0)
    n_acc = accept.sum(axis=0)
    profit_sum = (u[:, None] * accept).sum(axis=0)
    profit_mean = np.divide(
        profit_sum,
        n_acc,
        out=np.full(thresholds_arr.shape, np.nan),
        where=n_acc > 0,
    )

    good = y == 0
    g0 = good & (s == config.GENDER_MALE)
    g1 = good & (s == config.GENDER_FEMALE)
    if g0.any() and g1.any():
        eod_signed = accept[g1].mean(axis=0) - accept[g0].mean(axis=0)
        eod_abs = np.abs(eod_signed)
    else:
        eod_signed = np.full(thresholds_arr.shape, np.nan)
        eod_abs = np.full(thresholds_arr.shape, np.nan)

    mid = int(np.argmin(np.abs(accept_rate - 0.5)))
    out["mid_threshold"] = float(thresholds_arr[mid])
    out["mid_accept_rate"] = float(accept_rate[mid])
    out["mid_eod_abs"] = float(eod_abs[mid])
    out["mid_eod_signed"] = float(eod_signed[mid])

    for target, floor in specs:
        volume = accept_rate >= floor
        if not np.any(volume):
            volume = np.ones(thresholds_arr.shape, dtype=bool)
        best = int(np.nanargmax(np.where(volume, profit_mean, -np.inf)))
        feasible = volume & np.isfinite(eod_abs) & (eod_abs <= target)
        if np.any(feasible):
            chosen = int(np.nanargmax(np.where(feasible, profit_mean, -np.inf)))
            ok = True
        else:
            chosen = int(np.nanargmin(np.where(volume, eod_abs, np.inf)))
            ok = False
        cost = float(profit_mean[best] - profit_mean[chosen])
        out[_cof_key(target, floor, "cost")] = cost
        out[_cof_key(target, floor, "feasible")] = ok
    return out


def point_metrics_from_frontier(
    y_true: np.ndarray,
    y_score: np.ndarray,
    sensitive: np.ndarray,
    amount: np.ndarray,
    *,
    thresholds: tuple[float, ...] | None = None,
    cof_specs: tuple[tuple[float, float], ...] | None = None,
) -> dict:
    """Same metrics via the existing frontier helpers, for agreement tests."""
    grid = thresholds if thresholds is not None else config.COST_OF_FAIRNESS_THRESHOLD_GRID
    specs = cof_specs if cof_specs is not None else config.CLUSTER_COF_SPECS
    frontier = evaluate_frontier(
        y_true=np.asarray(y_true),
        y_score=np.asarray(y_score, dtype=float),
        sensitive=np.asarray(sensitive),
        amount=np.asarray(amount, dtype=float),
        thresholds=grid,
        fairness_metric_names=["equal_opportunity"],
    )
    mid = frontier.iloc[(frontier["accept_rate"] - 0.5).abs().argmin()]
    out = {
        "auc": float(mid["auc"]),
        "mid_threshold": float(mid["threshold"]),
        "mid_accept_rate": float(mid["accept_rate"]),
        "mid_eod_abs": float(mid["fairness_abs"]),
    }
    for target, floor in specs:
        sel = select_at_fairness_target(frontier, target, min_accept_rate=floor)
        out[_cof_key(target, floor, "cost")] = float(sel["cost_of_fairness_mean"])
        out[_cof_key(target, floor, "feasible")] = bool(sel["feasible"])
    return out


def repeat_rows(user_index: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Row positions after a cluster draw.

    `counts[k]` is how many times cluster k was drawn. A cluster drawn zero
    times drops out; a cluster drawn twice contributes its rows twice.
    """
    mult = np.asarray(counts, dtype=int)[np.asarray(user_index, dtype=int)]
    return np.repeat(np.arange(len(mult)), mult)


def sample_sizes(scores: pd.DataFrame) -> dict:
    """Loan, borrower, and non-default counts for one scored window."""
    user = scores["username"].astype(str)
    y = scores["y_true"].to_numpy()
    s = scores["sensitive"].to_numpy()
    n_by_user = user.value_counts()
    good = y == 0
    return {
        "n_loans": int(len(scores)),
        "n_users": int(user.nunique()),
        "share_loans_from_repeat_users": float(user.isin(n_by_user[n_by_user >= 2].index).mean()),
        "n_good_male": int((good & (s == config.GENDER_MALE)).sum()),
        "n_good_female": int((good & (s == config.GENDER_FEMALE)).sum()),
    }
