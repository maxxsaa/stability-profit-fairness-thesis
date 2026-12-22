import unittest

import numpy as np
import pandas as pd

from src.evaluation.cluster_stats import cluster_bootstrap, contrasts
from src.evaluation.group_gaps import (
    cost_of_fairness,
    keep_gap,
    keep_matrix,
    mid_index,
    standardised_gap,
)


class GroupGapTests(unittest.TestCase):
    def test_keep_gap_uses_repayers_only(self):
        keep = np.array([1, 0, 1, 1, 0, 0], bool)
        y = np.array([0, 0, 1, 0, 0, 1])
        a = np.array([1, 1, 1, 0, 0, 0], bool)
        self.assertAlmostEqual(keep_gap(keep, y, a, ~a), 0.5 - 0.5)

    def test_standardised_gap_removes_mix_effect(self):
        # Within each stratum both groups are kept at the same rate; only the
        # stratum mix differs, so the standardised gap is zero.
        strata = np.array(["x"] * 4 + ["z"] * 4)
        a = np.array([1, 1, 1, 0, 1, 0, 0, 0], bool)
        keep = np.array([1, 1, 1, 1, 0, 0, 0, 0], bool)
        y = np.zeros(8, int)
        self.assertNotAlmostEqual(keep_gap(keep, y, a, ~a), 0.0)
        self.assertAlmostEqual(standardised_gap(keep, y, a, ~a, strata), 0.0)

    def test_mid_index_half_keep(self):
        p = np.linspace(0.0, 1.0, 1001)
        keep = keep_matrix(p, np.array([0.2, 0.5, 0.8]))
        self.assertEqual(mid_index(keep), 1)

    def test_cost_of_fairness_zero_when_best_is_fair(self):
        rng = np.random.default_rng(0)
        p = rng.uniform(0, 0.8, 2000)
        y = (rng.uniform(size=2000) < p).astype(int)
        a = rng.uniform(size=2000) < 0.5
        keep = keep_matrix(p)
        u = np.where(y == 0, 1.0, -1.0)
        c = cost_of_fairness(keep, y, u, a, ~a, target=1.0)
        self.assertTrue(c["feasible"])
        self.assertAlmostEqual(c["cost"], 0.0)
        self.assertGreaterEqual(c["best_keep"], 0.5)

    def test_cluster_bootstrap_pairs_windows(self):
        df = pd.DataFrame({"username": list("aabbc"), "v": [1.0, 2.0, 3.0, 4.0, 5.0]})
        frames = {"w1": df, "w2": df}
        points, arrays = cluster_bootstrap(frames, lambda f: {"m": f["v"].mean()}, n_boot=50, seed=1)
        diff = contrasts(points, arrays, (("w1", "w2"),))
        self.assertAlmostEqual(float(diff["point"].iloc[0]), 0.0)
        self.assertAlmostEqual(float(diff["hi"].iloc[0]), 0.0)


if __name__ == "__main__":
    unittest.main()
