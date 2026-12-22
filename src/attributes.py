"""Protected-attribute specifications (gender and age)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from . import config


@dataclass(frozen=True)
class AttributeSpec:
    """Describes how to extract a binary/multiclass sensitive attribute."""

    name: str
    column: str
    levels: Sequence[object]
    label_map: dict[object, str] | None = None

    def series(self, df: pd.DataFrame) -> pd.Series:
        return df[self.column]

    def mask_primary_levels(self, df: pd.DataFrame) -> pd.Series:
        return df[self.column].isin(list(self.levels))

    def encoded(self, df: pd.DataFrame) -> np.ndarray:
        return df[self.column].to_numpy()


GENDER_SPEC = AttributeSpec(
    name="gender",
    column=config.GENDER_COL,
    levels=config.GENDER_LEVELS_PRIMARY,
    label_map={config.GENDER_MALE: "male", config.GENDER_FEMALE: "female"},
)

AGE_SPEC = AttributeSpec(
    name="age",
    column=config.AGE_COL,
    levels=tuple(name for _, _, name in config.AGE_BANDS),
    label_map=None,
)

ATTRIBUTE_REGISTRY: dict[str, AttributeSpec] = {
    GENDER_SPEC.name: GENDER_SPEC,
    AGE_SPEC.name: AGE_SPEC,
}


def get_attribute(name: str | None = None) -> AttributeSpec:
    key = name or config.PRIMARY_ATTRIBUTE
    if key not in ATTRIBUTE_REGISTRY:
        raise KeyError(f"Unknown attribute '{key}'. Known: {list(ATTRIBUTE_REGISTRY)}")
    return ATTRIBUTE_REGISTRY[key]
