"""Regression tests for the separation of training slopes, vanillas and structural information."""

import unittest
from unittest.mock import patch

import numpy as np
from hr.calibration import refine
from hr.optimise import marginal_settings
from hr.reduced_core import spectrum, supported
from hr.short_skew import fit_skew_surface, sample_slope


class SkewIdentificationTests(unittest.TestCase):
    def test_named_coordinates_remove_redundancy_and_check_whole_block(self):
        matrix = np.array([[4.0, 4.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 0.03]])
        indices = supported(matrix, [0, 1, 2, 3])
        self.assertEqual(len(indices), 2)
        self.assertIn(2, indices)
        self.assertEqual(spectrum(matrix[:, indices])["rank_at_spread_scale"], 2)
        self.assertEqual(supported(np.zeros((5, 3)), [0, 1, 2]), [])

    def test_exact_slope_and_bid_ask_outer_bound(self):
        strikes = np.linspace(-0.024, 0.024, 9)
        rows = [
            {"k": k, "mid": 0.5 - 1.5 * k, "bid": 0.5 - 1.5 * k - 0.01, "ask": 0.5 - 1.5 * k + 0.01}
            for k in strikes
        ]
        with patch("hr.short_skew.iv", side_effect=lambda r, value: value):
            weights, mid, se, outer = sample_slope(rows)
        self.assertAlmostEqual(mid, -1.5)
        self.assertLess(se, 1e-12)
        self.assertAlmostEqual(outer[0], mid - 0.01 * np.abs(weights).sum())
        self.assertAlmostEqual(outer[1], mid + 0.01 * np.abs(weights).sum())

    def test_reserved_quote_rejected_before_fitting_surface(self):
        with self.assertRaisesRegex(ValueError, "apprentissage"):
            fit_skew_surface(None, None, [{"test": True}], None)

    def test_fixed_core_can_score_a_penalized_residual_object(self):
        class Objective:
            def residuals(self, unit):
                return np.array([[2.0, 4.0]])

        _, cost, calls, _ = refine(Objective(), np.ones(2), [], 1, None, "")
        self.assertEqual(cost, 10.0)
        self.assertEqual(calls, 0)

    def test_fallback_for_sparse_internal_folds(self):
        self.assertEqual(
            marginal_settings({"primary": {"family": "identity"}}),
            {"penalty": 0.3, "mark_weight": 0.0},
        )


if __name__ == "__main__":
    unittest.main()
