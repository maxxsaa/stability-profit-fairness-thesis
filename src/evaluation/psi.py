"""Population stability index for score distributions.

Bin edges come from the reference sample (usually train). The 0.10 / 0.25
cutoffs used in credit monitoring are rules of thumb, not tests.
"""

from __future__ import annotations

import numpy as np


def population_stability_index(
    reference: np.ndarray,
    current: np.ndarray,
    *,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> tuple[float, int]:
    """Return (PSI, number of bins actually used).

    Quantile edges that collapse because of ties are merged.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        return float("nan"), 0
    probs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(ref, probs)
    edges = np.unique(edges)
    if len(edges) < 3:
        edges = np.array([ref.min() - 1e-9, ref.max() + 1e-9])
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts = np.histogram(ref, bins=edges)[0].astype(float)
    cur_counts = np.histogram(cur, bins=edges)[0].astype(float)
    ref_p = ref_counts / ref_counts.sum()
    cur_p = cur_counts / cur_counts.sum()
    ref_p = np.clip(ref_p, eps, None)
    cur_p = np.clip(cur_p, eps, None)
    ref_p = ref_p / ref_p.sum()
    cur_p = cur_p / cur_p.sum()
    psi = float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))
    return psi, int(len(edges) - 1)
