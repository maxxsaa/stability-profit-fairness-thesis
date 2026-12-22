"""Smoke tests for equal opportunity, demographic parity, and the new helpers."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.age_bands import assign_age_band  # noqa: E402
from src.evaluation.prespecified import (  # noqa: E402
    point_metrics,
    point_metrics_from_frontier,
    repeat_rows,
)
from src.evaluation.psi import population_stability_index  # noqa: E402
from src.metrics.fairness import (  # noqa: E402
    DemographicParityDifference,
    EqualOpportunityDifference,
)


class FairnessTests(unittest.TestCase):
    def test_equal_opportunity_is_gap_among_non_defaults(self):
        y = np.array([0, 0, 0, 0])
        sensitive = np.array([0, 0, 1, 1])
        accept = np.array([1, 1, 0, 0])
        gap = EqualOpportunityDifference().gap(y, accept, sensitive)
        self.assertAlmostEqual(gap.value, -1.0)
        self.assertEqual(gap.details["n_0"], 2)
        self.assertEqual(gap.details["n_1"], 2)

    def test_equal_opportunity_ignores_defaults(self):
        y = np.array([0, 1, 0, 1])
        sensitive = np.array([0, 0, 1, 1])
        accept = np.array([1, 0, 0, 1])
        gap = EqualOpportunityDifference().gap(y, accept, sensitive)
        self.assertAlmostEqual(gap.value, -1.0)

    def test_equal_opportunity_zero_when_rates_match(self):
        y = np.array([0, 0, 0, 0])
        sensitive = np.array([0, 0, 1, 1])
        accept = np.array([1, 0, 1, 0])
        gap = EqualOpportunityDifference().gap(y, accept, sensitive)
        self.assertAlmostEqual(gap.value, 0.0)

    def test_equal_opportunity_nan_if_a_group_has_no_goods(self):
        y = np.array([0, 0, 1])
        sensitive = np.array([0, 0, 1])
        accept = np.array([1, 0, 1])
        gap = EqualOpportunityDifference().gap(y, accept, sensitive)
        self.assertTrue(np.isnan(gap.value))

    def test_demographic_parity_uses_everyone(self):
        y = np.array([0, 1, 0, 1])
        sensitive = np.array([0, 0, 1, 1])
        accept = np.array([1, 0, 0, 1])
        gap = DemographicParityDifference().gap(y, accept, sensitive)
        self.assertAlmostEqual(gap.value, 0.0)

    def test_demographic_parity_gap(self):
        y = np.array([1, 1, 0, 0])
        sensitive = np.array([0, 0, 1, 1])
        accept = np.array([1, 1, 0, 0])
        gap = DemographicParityDifference().gap(y, accept, sensitive)
        self.assertAlmostEqual(gap.value, -1.0)


class PrespecifiedTests(unittest.TestCase):
    def test_repeat_rows_keeps_cluster_multiplicity(self):
        user_index = np.array([0, 0, 1])
        counts = np.array([2, 0])
        idx = repeat_rows(user_index, counts)
        self.assertTrue(np.array_equal(idx, np.array([0, 0, 1, 1])))

    def test_point_metrics_match_frontier_helpers(self):
        rng = np.random.default_rng(0)
        n = 400
        y = rng.integers(0, 2, size=n)
        p = rng.random(n)
        sensitive = rng.integers(0, 2, size=n)
        amount = rng.uniform(500, 3000, size=n)
        fast = point_metrics(y, p, sensitive, amount)
        slow = point_metrics_from_frontier(y, p, sensitive, amount)
        for key in ("auc", "mid_eod_abs", "cof_0.05_acc50_cost", "cof_0.02_acc50_cost"):
            self.assertAlmostEqual(fast[key], slow[key], places=6, msg=key)

    def test_psi_is_zero_on_the_same_scores_and_positive_after_a_shift(self):
        rng = np.random.default_rng(1)
        ref = rng.random(2000)
        same, _ = population_stability_index(ref, ref)
        self.assertLess(same, 1e-6)
        shifted, n_bins = population_stability_index(ref, ref + 0.2)
        self.assertGreater(shifted, 0.1)
        self.assertGreaterEqual(n_bins, 2)

    def test_age_bands_are_right_open(self):
        labels = assign_age_band(np.array([24.9, 25.0, 54.9, 55.0]))
        self.assertEqual(list(labels), ["under_25", "25_34", "45_54", "55_plus"])


if __name__ == "__main__":
    unittest.main()
