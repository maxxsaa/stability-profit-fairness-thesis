"""Fairness metrics (pluggable)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import MetricResult


def _rates_by_group(
    mask: np.ndarray,
    y_pred: np.ndarray,
    sensitive: np.ndarray,
    levels: tuple[object, object],
) -> tuple[float, float, dict]:
    g0, g1 = levels
    m0 = mask & (sensitive == g0)
    m1 = mask & (sensitive == g1)
    r0 = float(y_pred[m0].mean()) if m0.any() else float("nan")
    r1 = float(y_pred[m1].mean()) if m1.any() else float("nan")
    details = {
        "level_0": g0,
        "level_1": g1,
        "rate_0": r0,
        "rate_1": r1,
        "n_0": int(m0.sum()),
        "n_1": int(m1.sum()),
    }
    return r0, r1, details


@dataclass
class EqualOpportunityDifference:
    """TPR gap among true non-defaulters (good borrowers): P(accept | y=0, g).

    Positive value => group 1 (female if levels 0/1) accepted more among good loans.
    We typically report absolute gap for frontier plots via abs_gap=True in evaluation.
    """

    name: str = "equal_opportunity"
    levels: tuple[object, object] = (0, 1)

    def gap(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        sensitive: np.ndarray,
    ) -> MetricResult:
        good = y_true == 0
        r0, r1, details = _rates_by_group(good, y_pred, sensitive, self.levels)
        value = r1 - r0
        return MetricResult(self.name, float(value), details)


@dataclass
class DemographicParityDifference:
    """Overall acceptance-rate gap: P(accept | g)."""

    name: str = "demographic_parity"
    levels: tuple[object, object] = (0, 1)

    def gap(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        sensitive: np.ndarray,
    ) -> MetricResult:
        everyone = np.ones_like(y_true, dtype=bool)
        r0, r1, details = _rates_by_group(everyone, y_pred, sensitive, self.levels)
        value = r1 - r0
        return MetricResult(self.name, float(value), details)


FAIRNESS_METRICS = {
    "equal_opportunity": EqualOpportunityDifference,
    "demographic_parity": DemographicParityDifference,
}


def get_fairness_metric(name: str, **kwargs):
    if name not in FAIRNESS_METRICS:
        raise KeyError(f"Unknown fairness metric '{name}'. Known: {list(FAIRNESS_METRICS)}")
    return FAIRNESS_METRICS[name](**kwargs)
