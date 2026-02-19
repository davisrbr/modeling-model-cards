import math
import unittest

import numpy as np

from analysis.lib.stats_utils import metric_summary, paired_bootstrap_delta_ci, paired_permutation_pvalue


class TestStatsUtils(unittest.TestCase):
    def test_metric_summary_matches_expected_values(self) -> None:
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.0, 2.0, 4.0])
        out = metric_summary(y_true, y_pred)
        self.assertAlmostEqual(out["rmse"], np.sqrt(1.0 / 3.0), places=8)
        self.assertAlmostEqual(out["mae"], 1.0 / 3.0, places=8)
        self.assertAlmostEqual(out["r2"], 0.5, places=8)

    def test_paired_bootstrap_delta_ci_tracks_better_model_direction(self) -> None:
        y_true = np.array([0.0, 1.0, 2.0, 3.0])
        pred_a = np.array([0.8, 1.8, 2.8, 3.8])  # worse
        pred_b = np.array([0.2, 1.2, 2.2, 3.2])  # better
        ci = paired_bootstrap_delta_ci(y_true, pred_a, pred_b, n_boot=400, seed=1)
        self.assertLess(ci["delta_rmse"][1], 0.0)
        self.assertLess(ci["delta_mae"][1], 0.0)
        self.assertGreater(ci["delta_r2"][0], 0.0)

    def test_paired_bootstrap_delta_ci_empty_inputs_return_nan(self) -> None:
        y_true = np.array([], dtype=float)
        pred_a = np.array([], dtype=float)
        pred_b = np.array([], dtype=float)
        ci = paired_bootstrap_delta_ci(y_true, pred_a, pred_b, n_boot=10, seed=0)
        self.assertTrue(math.isnan(ci["delta_rmse"][0]))
        self.assertTrue(math.isnan(ci["delta_rmse"][1]))

    def test_paired_permutation_pvalue_handles_edge_cases(self) -> None:
        empty = paired_permutation_pvalue(np.array([], dtype=float), n_perm=100, seed=0)
        self.assertTrue(math.isnan(empty))

        zero = paired_permutation_pvalue(np.zeros(8, dtype=float), n_perm=200, seed=0)
        self.assertAlmostEqual(zero, 1.0, places=8)


if __name__ == "__main__":
    unittest.main()
