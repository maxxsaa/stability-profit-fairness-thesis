"""Small helpers for JSON summaries and run metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .. import config


def write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))
    return path


def frontier_window_summary(frontier: pd.DataFrame) -> list[dict]:
    """One compact row per model x window at the half-keep point and at peak utility."""
    rows = []
    for (model, window), g in frontier.groupby(["model", "window"], sort=False):
        g = g.sort_values("threshold")
        # operating point nearest accept_rate ~ 0.5
        idx = (g["accept_rate"] - 0.5).abs().idxmin()
        mid = g.loc[idx]
        best = g.loc[g["profit_mean"].idxmax()] if "profit_mean" in g else g.loc[g["profit"].idxmax()]
        rows.append(
            {
                "model": model,
                "window": window,
                "auc": float(mid["auc"]),
                "mid_accept_threshold": float(mid["threshold"]),
                "mid_accept_rate": float(mid["accept_rate"]),
                "mid_fairness_abs_eod": float(mid.get("fairness_abs__equal_opportunity", mid["fairness_abs"])),
                "mid_profit_mean": float(mid.get("profit_mean", mid["profit"])),
                "mid_accepted_default_rate": float(mid.get("accepted_default_rate", float("nan"))),
                "mid_mean_amount_accepted": float(mid.get("mean_amount_accepted", float("nan"))),
                "best_profit_mean": float(best.get("profit_mean", best["profit"])),
                "best_profit_threshold": float(best["threshold"]),
                "best_profit_fairness_abs": float(
                    best.get("fairness_abs__equal_opportunity", best["fairness_abs"])
                ),
            }
        )
    return rows


def default_run_manifest(**extra: Any) -> dict:
    return {
        "primary_attribute": config.PRIMARY_ATTRIBUTE,
        "fairness_primary": config.PRIMARY_FAIRNESS_METRIC,
        "fairness_secondary": config.SECONDARY_FAIRNESS_METRIC,
        "profit_primary": config.PRIMARY_PROFIT_METRIC,
        "margin_rate": config.UTILITY_MARGIN_RATE,
        "lgd": config.UTILITY_LGD,
        "break_even_pd": config.UTILITY_MARGIN_RATE
        / (config.UTILITY_MARGIN_RATE + config.UTILITY_LGD),
        "include_protected_as_feature": config.INCLUDE_PROTECTED_AS_FEATURE,
        "windows": {
            "train": [config.TRAIN_START, config.TRAIN_END],
            "oot": [config.OOT_START, config.OOT_END],
            "covid": [config.COVID_START, config.COVID_END],
        },
        **extra,
    }
