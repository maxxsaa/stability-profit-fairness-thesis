"""Borrower-level bootstrap for the pre-specified contrasts.

Within a replicate, usernames are drawn with replacement from the union of
borrowers in the windows being compared. Each drawn username contributes every
loan that username has in a window, once per draw. Window differences inside
one replicate use that same draw, so a person who borrows in two windows stays
paired.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from .prespecified import point_metrics, repeat_rows

METRIC_KEYS = (
    "auc",
    "mid_eod_abs",
    "cof_0.05_acc50_cost",
    "cof_0.02_acc50_cost",
)


def _as_blocks(scores: pd.DataFrame, user_codes: dict[str, int]) -> dict[str, np.ndarray]:
    username = scores["username"].astype(str).to_numpy()
    unknown = [u for u in pd.unique(username) if u not in user_codes]
    if unknown:
        raise KeyError(f"Usernames missing from the code map: {unknown[:3]}")
    return {
        "user_index": np.array([user_codes[u] for u in username], dtype=int),
        "y": scores["y_true"].to_numpy(),
        "p": scores["y_score"].to_numpy(),
        "s": scores["sensitive"].to_numpy(),
        "a": scores["amount"].to_numpy(),
    }


def _union_codes(frames: dict[str, pd.DataFrame]) -> dict[str, int]:
    names: list[str] = []
    for frame in frames.values():
        names.extend(frame["username"].astype(str).unique().tolist())
    unique = pd.unique(np.array(names, dtype=object))
    return {str(name): i for i, name in enumerate(unique)}


def _metrics_on_draw(block: dict[str, np.ndarray], counts: np.ndarray) -> dict | None:
    idx = repeat_rows(block["user_index"], counts)
    if len(idx) < 20:
        return None
    metrics = point_metrics(block["y"][idx], block["p"][idx], block["s"][idx], block["a"][idx])
    if not np.isfinite(metrics["auc"]) or not np.isfinite(metrics["mid_eod_abs"]):
        return None
    if not np.isfinite(metrics["cof_0.05_acc50_cost"]):
        return None
    return metrics


def bootstrap_paired(
    frames: dict[str, pd.DataFrame],
    *,
    n_boot: int | None = None,
    seed: int | None = None,
) -> tuple[dict[str, dict], dict[str, dict[str, np.ndarray]], int]:
    """Paired cluster bootstrap.

    Returns point estimates per frame name, bootstrap metric arrays per frame
    name, and the number of successful replicates.
    """
    n_boot = config.CLUSTER_BOOTSTRAP_N if n_boot is None else n_boot
    seed = config.CLUSTER_BOOTSTRAP_SEED if seed is None else seed
    codes = _union_codes(frames)
    n_users = len(codes)
    blocks = {name: _as_blocks(frame, codes) for name, frame in frames.items()}
    points = {
        name: point_metrics(block["y"], block["p"], block["s"], block["a"])
        for name, block in blocks.items()
    }
    store = {name: {key: [] for key in METRIC_KEYS} for name in frames}
    rng = np.random.default_rng(seed)
    used = 0
    for _ in range(n_boot):
        drawn = rng.integers(0, n_users, size=n_users)
        counts = np.bincount(drawn, minlength=n_users)
        replicate = {name: _metrics_on_draw(block, counts) for name, block in blocks.items()}
        if any(value is None for value in replicate.values()):
            continue
        used += 1
        for name, metrics in replicate.items():
            for key in METRIC_KEYS:
                store[name][key].append(metrics[key])
    arrays = {
        name: {key: np.asarray(values, dtype=float) for key, values in keys.items()}
        for name, keys in store.items()
    }
    return points, arrays, used


def summarize_intervals(
    points: dict[str, dict],
    arrays: dict[str, dict[str, np.ndarray]],
    *,
    group: str,
) -> list[dict]:
    rows = []
    for name, point in points.items():
        for key in METRIC_KEYS:
            series = arrays[name][key]
            rows.append(
                {
                    "group": group,
                    "sample": name,
                    "metric": key,
                    "point": point.get(key),
                    "boot_mean": float(series.mean()) if len(series) else float("nan"),
                    "ci_low": float(np.quantile(series, 0.025)) if len(series) else float("nan"),
                    "ci_high": float(np.quantile(series, 0.975)) if len(series) else float("nan"),
                    "n_boot": int(len(series)),
                }
            )
    return rows


def summarize_contrasts(
    points: dict[str, dict],
    arrays: dict[str, dict[str, np.ndarray]],
    pairs: tuple[tuple[str, str], ...],
    *,
    group: str,
) -> list[dict]:
    """Contrast is `left` minus `right` on paired replicates."""
    rows = []
    for left, right in pairs:
        for key in METRIC_KEYS:
            diff = arrays[left][key] - arrays[right][key]
            lo = float(np.quantile(diff, 0.025)) if len(diff) else float("nan")
            hi = float(np.quantile(diff, 0.975)) if len(diff) else float("nan")
            point = float(points[left][key] - points[right][key])
            rows.append(
                {
                    "group": group,
                    "metric": key,
                    "contrast": f"{left}_minus_{right}",
                    "point": point,
                    "boot_mean": float(diff.mean()) if len(diff) else float("nan"),
                    "ci_low": lo,
                    "ci_high": hi,
                    "ci_excludes_zero": bool(len(diff) and not (lo <= 0 <= hi)),
                    "n_boot": int(len(diff)),
                }
            )
    return rows
