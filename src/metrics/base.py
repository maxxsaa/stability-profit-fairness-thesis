"""Shared metric types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class MetricResult:
    name: str
    value: float
    details: dict | None = None


class FairnessMetric(Protocol):
    name: str

    def gap(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        sensitive: np.ndarray,
    ) -> MetricResult:
        """Return signed or absolute group gap (documented per metric)."""
        ...


class ProfitMetric(Protocol):
    name: str

    def portfolio_value(
        self,
        *,
        y_true: np.ndarray,
        y_score: np.ndarray,
        accept_mask: np.ndarray,
        amount: np.ndarray,
        **kwargs,
    ) -> MetricResult:
        """Economic value of the accepted portfolio (higher is better)."""
        ...
