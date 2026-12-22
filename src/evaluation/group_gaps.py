"""Keep-rate gaps between any two groups on the dense cutoff grid.

The gender, age, and country analyses all ask the same question: at a given
cutoff, how often are repaying members of group A kept compared with repaying
members of group B? These helpers answer it for arbitrary boolean group masks
so the secondary scripts do not each re-implement the threshold search.
"""

from __future__ import annotations

import numpy as np

from .. import config

GRID = np.asarray(config.COST_OF_FAIRNESS_THRESHOLD_GRID, dtype=float)


def keep_matrix(p: np.ndarray, grid: np.ndarray = GRID) -> np.ndarray:
    """Boolean matrix (loans × cutoffs): loan kept when score < cutoff."""
    return np.asarray(p, dtype=float)[:, None] < grid[None, :]


def mid_index(keep: np.ndarray) -> int:
    """Grid index whose keep rate is closest to one half."""
    return int(np.argmin(np.abs(keep.mean(axis=0) - 0.5)))


def rate(keep_col: np.ndarray, mask: np.ndarray) -> float:
    return float(keep_col[mask].mean()) if mask.any() else float("nan")


def keep_gap(keep_col: np.ndarray, y: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Keep rate among repayers in A minus keep rate among repayers in B."""
    good = np.asarray(y) == 0
    return rate(keep_col, good & a) - rate(keep_col, good & b)


def standardised_gap(
    keep_col: np.ndarray,
    y: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    strata: np.ndarray,
) -> float:
    """Gap after giving B's repayers the same stratum mix as A's repayers.

    rate_A − Σ_s w_s · rate_B,s with w_s the share of A's repayers in stratum s.
    Strata with no B repayers are dropped and the weights renormalised.
    """
    good = np.asarray(y) == 0
    ta = good & a
    tb = good & b
    if not ta.any() or not tb.any():
        return float("nan")
    _, codes = np.unique(np.asarray(strata).astype(str), return_inverse=True)
    k = keep_col.astype(float)
    n_a = np.bincount(codes[ta], minlength=codes.max() + 1).astype(float)
    n_b = np.bincount(codes[tb], minlength=codes.max() + 1).astype(float)
    kept_b = np.bincount(codes[tb], weights=k[tb], minlength=codes.max() + 1)
    usable = (n_a > 0) & (n_b > 0)
    if not usable.any():
        return float("nan")
    w = n_a[usable] / n_a[usable].sum()
    rate_b = kept_b[usable] / n_b[usable]
    return float(k[ta].mean() - np.sum(w * rate_b))


def loan_utility(
    p_or_y: np.ndarray,
    amount: np.ndarray,
    *,
    margin: float | np.ndarray = config.UTILITY_MARGIN_RATE,
    lgd: float = config.UTILITY_LGD,
) -> np.ndarray:
    """(1 − p)·m·A − p·LGD·A per loan; pass realised y instead of p for realised value."""
    q = np.asarray(p_or_y, dtype=float)
    a = np.asarray(amount, dtype=float)
    return (1.0 - q) * (np.asarray(margin) * a) - q * (lgd * a)


def cost_of_fairness(
    keep: np.ndarray,
    y: np.ndarray,
    utility: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    *,
    target: float,
    floor: float = 0.50,
    objective: str = "per_kept",
) -> dict:
    """Best objective under the keep floor, minus best that also meets |gap| ≤ target.

    objective="per_kept": mean utility over kept loans (thesis primary).
    objective="per_book": total utility of kept loans divided by all applicants.
    """
    good = np.asarray(y) == 0
    keep_f = keep.astype(float)
    keep_rate = keep_f.mean(axis=0)
    n_kept = keep_f.sum(axis=0)
    total = (keep_f * np.asarray(utility, dtype=float)[:, None]).sum(axis=0)
    if objective == "per_kept":
        value = np.divide(total, n_kept, out=np.full_like(total, np.nan), where=n_kept > 0)
    elif objective == "per_book":
        value = total / len(keep_f)
    else:
        raise ValueError(objective)
    ra = keep_f[good & a].mean(axis=0) if (good & a).any() else np.full(keep.shape[1], np.nan)
    rb = keep_f[good & b].mean(axis=0) if (good & b).any() else np.full(keep.shape[1], np.nan)
    gap = ra - rb
    ok = (keep_rate >= floor - 1e-12) & np.isfinite(value)
    out = {
        "feasible": False,
        "best_value": float("nan"),
        "best_keep": float("nan"),
        "best_threshold": float("nan"),
        "best_gap": float("nan"),
        "fair_value": float("nan"),
        "fair_keep": float("nan"),
        "fair_threshold": float("nan"),
        "fair_gap": float("nan"),
        "cost": float("nan"),
    }
    if not ok.any():
        return out
    best = int(np.flatnonzero(ok)[np.argmax(value[ok])])
    out.update(
        best_value=float(value[best]),
        best_keep=float(keep_rate[best]),
        best_threshold=float(GRID[best]) if keep.shape[1] == len(GRID) else float("nan"),
        best_gap=float(gap[best]),
    )
    fair = ok & (np.abs(gap) <= target + 1e-12)
    if not fair.any():
        return out
    j = int(np.flatnonzero(fair)[np.argmax(value[fair])])
    out.update(
        feasible=True,
        fair_value=float(value[j]),
        fair_keep=float(keep_rate[j]),
        fair_threshold=float(GRID[j]) if keep.shape[1] == len(GRID) else float("nan"),
        fair_gap=float(gap[j]),
        cost=float(value[best] - value[j]),
    )
    return out
