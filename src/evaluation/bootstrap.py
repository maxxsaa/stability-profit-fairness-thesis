"""Bootstrap helpers for uncertainty on score-based metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .. import config
from ..metrics import get_fairness_metric
from .cost_of_fairness import select_at_fairness_target
from .frontier import accept_mask_from_scores, evaluate_frontier

# Slightly coarser than COST_OF_FAIRNESS grid — bootstrap is Monte Carlo heavy
_BOOT_THRESHOLDS = tuple(round(x, 3) for x in [i / 100 for i in range(5, 81, 2)])


def _frontier(scores: pd.DataFrame) -> pd.DataFrame:
    return evaluate_frontier(
        y_true=scores["y_true"].to_numpy(),
        y_score=scores["y_score"].to_numpy(),
        sensitive=scores["sensitive"].to_numpy(),
        amount=scores["amount"].to_numpy(),
        thresholds=_BOOT_THRESHOLDS,
    )


def _point_estimates(scores: pd.DataFrame) -> dict:
    y = scores["y_true"].to_numpy()
    p = scores["y_score"].to_numpy()
    s = scores["sensitive"].to_numpy()
    try:
        auc = float(roc_auc_score(y, p))
    except ValueError:
        auc = float("nan")

    frontier = _frontier(scores)
    mid = frontier.iloc[(frontier["accept_rate"] - 0.5).abs().argmin()]
    eod = get_fairness_metric("equal_opportunity")
    dp = get_fairness_metric("demographic_parity")
    acc = accept_mask_from_scores(p, float(mid["threshold"]))
    eod_gap = eod.gap(y, acc.astype(int), s)
    dp_gap = dp.gap(y, acc.astype(int), s)

    out = {
        "auc": auc,
        "mid_threshold": float(mid["threshold"]),
        "mid_accept_rate": float(mid["accept_rate"]),
        "mid_eod_abs": abs(float(eod_gap.value)),
        "mid_dp_abs": abs(float(dp_gap.value)),
        "mid_profit_mean": float(mid["profit_mean"]),
        "mean_y": float(np.mean(y)),
        "mean_score": float(np.mean(p)),
        "calibration_gap": float(np.mean(p) - np.mean(y)),
    }
    for target in (0.02, 0.05):
        for floor in (0.30, 0.50):
            sel = select_at_fairness_target(
                frontier, target, min_accept_rate=floor
            )
            key = f"cof_{target:.2f}_acc{int(floor * 100)}"
            out[f"{key}_cost"] = sel["cost_of_fairness_mean"]
            out[f"{key}_util"] = sel["profit_mean"]
            out[f"{key}_feasible"] = sel["feasible"]
    return out


def bootstrap_scores(
    scores: pd.DataFrame,
    *,
    n_boot: int = config.BOOTSTRAP_N,
    seed: int = config.BOOTSTRAP_SEED,
) -> pd.DataFrame:
    """Resample rows with replacement; return one metrics row per replicate."""
    rng = np.random.default_rng(seed)
    n = len(scores)
    rows = []
    idx_all = np.arange(n)
    for b in range(n_boot):
        draw = rng.choice(idx_all, size=n, replace=True)
        sample = scores.iloc[draw].reset_index(drop=True)
        if sample["y_true"].nunique() < 2:
            continue
        metrics = _point_estimates(sample)
        metrics["boot_id"] = b
        rows.append(metrics)
    return pd.DataFrame(rows)


def summarize_bootstrap(boot: pd.DataFrame, point: dict) -> list[dict]:
    """Point estimate + percentile CI for each metric column."""
    out = []
    skip = {"boot_id", "model", "window"}
    for col in boot.columns:
        if col in skip or col.endswith("_feasible"):
            continue
        if not pd.api.types.is_numeric_dtype(boot[col]):
            continue
        series = pd.to_numeric(boot[col], errors="coerce").dropna()
        if series.empty:
            continue
        out.append(
            {
                "metric": col,
                "point": point.get(col),
                "boot_mean": float(series.mean()),
                "ci_low": float(series.quantile(0.025)),
                "ci_high": float(series.quantile(0.975)),
                "n_boot": int(series.shape[0]),
            }
        )
    return out
