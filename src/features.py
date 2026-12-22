"""Feature lists and light preprocessing helpers."""

from __future__ import annotations

from typing import Iterable

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from . import config


def model_feature_columns(*, include_protected: bool | None = None) -> list[str]:
    include_protected = (
        config.INCLUDE_PROTECTED_AS_FEATURE if include_protected is None else include_protected
    )
    cols = list(config.MODEL_FEATURES)
    if include_protected and config.GENDER_COL not in cols:
        cols = [config.GENDER_COL, *cols]
    # Guard against leakage sneaking into the list
    blocked = set(config.LEAKAGE_FEATURE_BLOCKLIST)
    return [c for c in cols if c not in blocked]


def assert_no_leakage(columns: Iterable[str]) -> None:
    overlap = set(columns) & set(config.LEAKAGE_FEATURE_BLOCKLIST)
    if overlap:
        raise ValueError(f"Leakage columns requested as features: {sorted(overlap)}")


def build_preprocess(feature_columns: list[str] | None = None) -> ColumnTransformer:
    """Impute + scale numerics; impute + one-hot categoricals."""
    from sklearn.preprocessing import StandardScaler

    cols = feature_columns or model_feature_columns()
    assert_no_leakage(cols)

    categorical = [c for c in config.CATEGORICAL_FEATURES if c in cols]
    numeric = [c for c in config.NUMERIC_FEATURES if c in cols]
    leftover = [c for c in cols if c not in categorical and c not in numeric]
    numeric = numeric + leftover

    transformers = []
    if numeric:
        transformers.append(
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def coerce_feature_frame(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    cols = columns or model_feature_columns()
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing feature columns: {missing}")
    out = df[cols].copy()
    for c in config.NUMERIC_FEATURES:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out
