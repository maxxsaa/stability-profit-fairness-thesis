"""Generic paired borrower-cluster bootstrap for arbitrary statistics.

`cluster_bootstrap_paired` in cluster_bootstrap.py is tied to the four
pre-specified metrics. The secondary analyses need other statistics (country
gaps, standardised gaps, age-blind differences), so this module resamples
borrowers once per draw and hands each window's resampled frame to a caller
supplied function that returns a dict of named statistics.

Borrowers are drawn from the union of all windows, so a borrower who appears
in two windows carries the same multiplicity in both (paired contrasts).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable

import numpy as np
import pandas as pd

StatFn = Callable[[pd.DataFrame], dict]


def cluster_bootstrap(
    frames: dict[str, pd.DataFrame],
    stat_fn: StatFn,
    *,
    n_boot: int,
    seed: int,
    user_col: str = "username",
) -> tuple[dict[str, dict], dict[str, dict[str, np.ndarray]]]:
    users = pd.Index(
        pd.unique(np.concatenate([f[user_col].astype(str).to_numpy() for f in frames.values()]))
    )
    codes = {k: users.get_indexer(f[user_col].astype(str)) for k, f in frames.items()}
    points = {k: stat_fn(f) for k, f in frames.items()}
    draws: dict[str, dict[str, list]] = {k: defaultdict(list) for k in frames}
    rng = np.random.default_rng(seed)
    n_users = len(users)
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, n_users, n_users), minlength=n_users)
        for k, f in frames.items():
            idx = np.repeat(np.arange(len(f)), counts[codes[k]])
            stats = stat_fn(f.iloc[idx])
            for key, val in stats.items():
                draws[k][key].append(val)
    arrays = {k: {key: np.asarray(v, dtype=float) for key, v in d.items()} for k, d in draws.items()}
    return points, arrays


def _interval(values: np.ndarray, alpha: float) -> tuple[float, float, float, int]:
    v = values[np.isfinite(values)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan"), 0
    lo, hi = np.quantile(v, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi), float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"), len(v)


def summarize(
    points: dict[str, dict],
    arrays: dict[str, dict[str, np.ndarray]],
    *,
    group: str = "",
    alpha: float = 0.05,
) -> pd.DataFrame:
    rows = []
    for window, stats in points.items():
        for key, point in stats.items():
            lo, hi, se, n = _interval(arrays[window][key], alpha)
            rows.append(
                {
                    "group": group,
                    "window": window,
                    "metric": key,
                    "point": float(point),
                    "lo": lo,
                    "hi": hi,
                    "se": se,
                    "n_boot_valid": n,
                }
            )
    return pd.DataFrame(rows)


def contrasts(
    points: dict[str, dict],
    arrays: dict[str, dict[str, np.ndarray]],
    pairs: tuple[tuple[str, str], ...],
    *,
    group: str = "",
    alpha: float = 0.05,
) -> pd.DataFrame:
    rows = []
    for a, b in pairs:
        if a not in points or b not in points:
            continue
        for key in points[a]:
            if key not in points[b]:
                continue
            diff = arrays[a][key] - arrays[b][key]
            lo, hi, se, n = _interval(diff, alpha)
            rows.append(
                {
                    "group": group,
                    "contrast": f"{a}_minus_{b}",
                    "metric": key,
                    "point": float(points[a][key] - points[b][key]),
                    "lo": lo,
                    "hi": hi,
                    "se": se,
                    "n_boot_valid": n,
                }
            )
    return pd.DataFrame(rows)
