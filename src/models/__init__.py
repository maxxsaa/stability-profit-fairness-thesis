"""Model wrappers (scikit-learn / XGBoost)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ..features import build_preprocess, model_feature_columns


class Scorer(Protocol):
    name: str

    def fit(self, X, y) -> Any: ...

    def predict_proba(self, X) -> np.ndarray:
        """Return P(default=1)."""
        ...


@dataclass
class LogisticScorer:
    name: str = "logistic"
    max_iter: int = 1000
    class_weight: str | dict | None = None
    random_state: int = 42
    _pipe: Pipeline | None = None

    def fit(self, X, y):
        cols = list(X.columns) if hasattr(X, "columns") else model_feature_columns()
        pre = build_preprocess(cols)
        clf = LogisticRegression(
            max_iter=self.max_iter,
            class_weight=self.class_weight,
            random_state=self.random_state,
        )
        self._pipe = Pipeline([("preprocess", pre), ("clf", clf)])
        self._pipe.fit(X, y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        if self._pipe is None:
            raise RuntimeError("Model not fitted")
        return self._pipe.predict_proba(X)[:, 1]


@dataclass
class XGBoostScorer:
    name: str = "xgboost"
    random_state: int = 42
    n_estimators: int = 200
    max_depth: int = 4
    learning_rate: float = 0.05
    _pipe: Pipeline | None = None

    def fit(self, X, y):
        from xgboost import XGBClassifier

        cols = list(X.columns) if hasattr(X, "columns") else model_feature_columns()
        pre = build_preprocess(cols)
        clf = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
            n_jobs=4,
            eval_metric="logloss",
        )
        self._pipe = Pipeline([("preprocess", pre), ("clf", clf)])
        self._pipe.fit(X, y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        if self._pipe is None:
            raise RuntimeError("Model not fitted")
        return self._pipe.predict_proba(X)[:, 1]


MODEL_REGISTRY = {
    "logistic": LogisticScorer,
    "xgboost": XGBoostScorer,
}


def get_model(name: str, **kwargs) -> Scorer:
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model '{name}'. Known: {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](**kwargs)
