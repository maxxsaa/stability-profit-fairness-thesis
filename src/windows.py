"""Analysis-window helpers."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import config


@dataclass(frozen=True)
class Window:
    name: str
    start: str  # inclusive
    end: str  # exclusive


WINDOWS: dict[str, Window] = {
    "train": Window("train", config.TRAIN_START, config.TRAIN_END),
    "oot": Window("oot", config.OOT_START, config.OOT_END),
    "covid": Window("covid", config.COVID_START, config.COVID_END),
}


def mask_window(df: pd.DataFrame, window: Window | str, date_col: str = "LoanDate") -> pd.Series:
    w = WINDOWS[window] if isinstance(window, str) else window
    dates = pd.to_datetime(df[date_col], errors="coerce")
    return (dates >= w.start) & (dates < w.end)


def list_windows() -> list[str]:
    return list(WINDOWS.keys())
