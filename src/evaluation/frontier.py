"""Fairness–profit frontier evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .. import config
from ..attributes import AttributeSpec, get_attribute
from ..metrics import get_fairness_metric, get_profit_metric


@dataclass
class FrontierPoint:
    threshold: float
    accept_rate: float
    auc: float | None
    fairness: float
    fairness_abs: float
    profit: float
    n_accepted: int
    details: dict


def accept_mask_from_scores(y_score: np.ndarray, threshold: float) -> np.ndarray:
    """Accept / keep loan if predicted PD < threshold."""
    return np.asarray(y_score) < threshold


def evaluate_frontier(
    *,
    y_true: np.ndarray,
    y_score: np.ndarray,
    sensitive: np.ndarray,
    amount: np.ndarray,
    thresholds: Sequence[float] | None = None,
    fairness_metric_names: Sequence[str] | None = None,
    profit_metric_name: str | None = None,
    profit_metric_params: dict | None = None,
    profit_kwargs: dict | None = None,
    # backward-compatible single-name alias
    fairness_metric_name: str | None = None,
) -> pd.DataFrame:
    """Sweep thresholds and return one frontier row per cutoff.

    profit_metric_params → constructor (e.g. margin_rate, lgd)
    profit_kwargs → portfolio_value extras (e.g. cash_components)
    """
    thresholds = list(thresholds or config.THRESHOLD_GRID)
    if fairness_metric_names is None:
        primary = fairness_metric_name or config.PRIMARY_FAIRNESS_METRIC
        secondary = config.SECONDARY_FAIRNESS_METRIC
        fairness_metric_names = [primary]
        if secondary and secondary != primary:
            fairness_metric_names.append(secondary)

    fair_metrics = [get_fairness_metric(n) for n in fairness_metric_names]
    # Backward compatible: if only profit_kwargs has margin_rate/lgd, treat as constructor params
    init_params = dict(profit_metric_params or {})
    call_kwargs = dict(profit_kwargs or {})
    for key in ("margin_rate", "lgd"):
        if key in call_kwargs and key not in init_params:
            init_params[key] = call_kwargs.pop(key)
    profit = get_profit_metric(
        profit_metric_name or config.PRIMARY_PROFIT_METRIC,
        **init_params,
    )

    try:
        auc = float(roc_auc_score(y_true, y_score))
    except ValueError:
        auc = float("nan")

    primary_name = fairness_metric_names[0]
    rows: list[dict] = []
    for t in thresholds:
        acc = accept_mask_from_scores(y_score, t)
        y_pred = acc.astype(int)
        p_res = profit.portfolio_value(
            y_true=y_true,
            y_score=y_score,
            accept_mask=acc,
            amount=amount,
            **call_kwargs,
        )
        n_acc = int(acc.sum())
        if n_acc:
            accepted_default_rate = float(np.asarray(y_true)[acc].mean())
            mean_amount_accepted = float(np.asarray(amount)[acc].mean())
        else:
            accepted_default_rate = float("nan")
            mean_amount_accepted = float("nan")
        row: dict = {
            "threshold": t,
            "accept_rate": float(acc.mean()),
            "n_accepted": n_acc,
            "accepted_default_rate": accepted_default_rate,
            "mean_amount_accepted": mean_amount_accepted,
            "auc": auc,
            "profit_name": p_res.name,
            "profit_total": p_res.value,
            "profit_mean": (
                float(p_res.details.get("mean_utility_accepted", float("nan")))
                if p_res.details
                else float("nan")
            ),
            "profit": p_res.value,
        }
        if init_params:
            row["profit_params"] = str(init_params)
        for metric in fair_metrics:
            f_res = metric.gap(y_true, y_pred, sensitive)
            row[f"fairness__{metric.name}"] = f_res.value
            row[f"fairness_abs__{metric.name}"] = (
                abs(f_res.value) if f_res.value == f_res.value else float("nan")
            )
        row["fairness_name"] = primary_name
        row["fairness"] = row[f"fairness__{primary_name}"]
        row["fairness_abs"] = row[f"fairness_abs__{primary_name}"]
        rows.append(row)
    return pd.DataFrame(rows)


def frontier_for_frame(
    df: pd.DataFrame,
    y_score: np.ndarray,
    *,
    attribute: AttributeSpec | str | None = None,
    label_col: str = "default_12m",
    amount_col: str = "Amount",
    **kwargs,
) -> pd.DataFrame:
    if isinstance(attribute, AttributeSpec):
        attr = attribute
    else:
        attr = get_attribute(attribute)
    y_true = df[label_col].to_numpy()
    sensitive = attr.encoded(df)
    amount = pd.to_numeric(df[amount_col], errors="coerce").fillna(0).to_numpy()
    return evaluate_frontier(
        y_true=y_true,
        y_score=y_score,
        sensitive=sensitive,
        amount=amount,
        **kwargs,
    )
