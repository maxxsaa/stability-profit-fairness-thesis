"""Profit / utility metrics (pluggable).

Primary: expected_cost_utility — aligned with 12m default labels.
Later: snapshot_cash or other variants can register here without touching callers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import config
from .base import MetricResult


@dataclass
class ExpectedCostUtility:
    """Horizon-aligned expected utility for accepted loans.

    For each loan i with predicted PD p_i and amount A_i:
        margin_i = margin_rate * A_i
        loss_i   = lgd * A_i
        u_i      = (1 - p_i) * margin_i - p_i * loss_i

    Portfolio value = sum of u_i over accepted loans (accept_mask).
    Higher is better.

    Note: uses model scores p_i (ex ante), not realised defaults, so the frontier
    is a decision-utility curve. Realised outcomes are assessed separately via
    classification metrics / secondary cash metrics.
    """

    name: str = "expected_cost_utility"
    margin_rate: float = config.UTILITY_MARGIN_RATE
    lgd: float = config.UTILITY_LGD

    def per_loan_utility(self, y_score: np.ndarray, amount: np.ndarray) -> np.ndarray:
        p = np.asarray(y_score, dtype=float)
        a = np.asarray(amount, dtype=float)
        margin = self.margin_rate * a
        loss = self.lgd * a
        return (1.0 - p) * margin - p * loss

    def portfolio_value(
        self,
        *,
        y_true: np.ndarray,
        y_score: np.ndarray,
        accept_mask: np.ndarray,
        amount: np.ndarray,
        **kwargs,
    ) -> MetricResult:
        u = self.per_loan_utility(y_score, amount)
        accepted = np.asarray(accept_mask, dtype=bool)
        total = float(u[accepted].sum()) if accepted.any() else 0.0
        n_acc = int(accepted.sum())
        return MetricResult(
            self.name,
            total,
            {
                "n_accepted": n_acc,
                "mean_utility_accepted": float(u[accepted].mean()) if n_acc else float("nan"),
                "margin_rate": self.margin_rate,
                "lgd": self.lgd,
            },
        )


@dataclass
class SnapshotCashPnL:
    """Secondary / descriptive: snapshot cash proxy (NOT pure 12m).

    pi = PrincipalPaymentsMade + InterestAndPenaltyPaymentsMade
         + PrincipalRecovery - Amount

    Missing recovery treated as 0. Requires columns passed via kwargs
    `cash_components` dict of arrays, or will return NaN.
    """

    name: str = "snapshot_cash"

    def portfolio_value(
        self,
        *,
        y_true: np.ndarray,
        y_score: np.ndarray,
        accept_mask: np.ndarray,
        amount: np.ndarray,
        **kwargs,
    ) -> MetricResult:
        components = kwargs.get("cash_components")
        if components is None:
            return MetricResult(self.name, float("nan"), {"error": "cash_components not provided"})
        ppm = np.asarray(components.get("PrincipalPaymentsMade", 0.0), dtype=float)
        ipm = np.asarray(components.get("InterestAndPenaltyPaymentsMade", 0.0), dtype=float)
        prec = np.asarray(components.get("PrincipalRecovery", 0.0), dtype=float)
        a = np.asarray(amount, dtype=float)
        pi = np.nan_to_num(ppm, nan=0.0) + np.nan_to_num(ipm, nan=0.0) + np.nan_to_num(prec, nan=0.0) - a
        accepted = np.asarray(accept_mask, dtype=bool)
        total = float(pi[accepted].sum()) if accepted.any() else 0.0
        return MetricResult(
            self.name,
            total,
            {
                "n_accepted": int(accepted.sum()),
                "warning": "snapshot cash is not horizon-aligned with default_12m",
            },
        )


PROFIT_METRICS = {
    "expected_cost_utility": ExpectedCostUtility,
    "snapshot_cash": SnapshotCashPnL,
}


def get_profit_metric(name: str, **kwargs):
    if name not in PROFIT_METRICS:
        raise KeyError(f"Unknown profit metric '{name}'. Known: {list(PROFIT_METRICS)}")
    return PROFIT_METRICS[name](**kwargs)
