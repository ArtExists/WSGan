"""Unit tests for GZSL metrics and leakage prevention assertions."""

import unittest
import numpy as np

from src.gzsl import (
    assert_no_test_leakage,
    compute_gzsl_metrics,
    compute_per_class_accuracy,
)


class TestGZSLMetricsAndLeakage(unittest.TestCase):
    def test_hand_computed_metrics(self) -> None:
        """Per-class accuracy, ZSL top-1, and GZSL U/S/H must match hand calculation."""
        # Seen classes: {0, 1}; Unseen classes: {2, 3}
        # Seen test samples (4 total):
        #   class 0: [0, 0, 1] -> 2/3 correct
        #   class 1: [1, 1]    -> 2/2 correct
        #   => S = (2/3 + 1.0) / 2 = 5/6
        seen_y_true = np.array([0, 0, 0, 1, 1])
        seen_y_pred = np.array([0, 0, 1, 1, 1])

        # Unseen test samples (4 total):
        #   class 2: [2, 0]    -> 1/2 correct (GZSL); ZSL restricted to {2,3}: [2, 2] -> 2/2
        #   class 3: [3, 3, 2] -> 2/3 correct (GZSL); ZSL restricted to {2,3}: [3, 3, 2] -> 2/3
        #   => U = (1/2 + 2/3) / 2 = 7/12
        #   => H = 2 * (5/6) * (7/12) / (5/6 + 7/12) = (35/36) / (17/12) = 35/51
        unseen_y_true = np.array([2, 2, 3, 3, 3])
        unseen_y_pred_gzsl = np.array([2, 0, 3, 3, 2])
        unseen_y_pred_zsl = np.array([2, 2, 3, 3, 2])

        per_cls_seen = compute_per_class_accuracy(seen_y_true, seen_y_pred, [0, 1])
        self.assertAlmostEqual(per_cls_seen[0], 2.0 / 3.0, places=7)
        self.assertAlmostEqual(per_cls_seen[1], 1.0, places=7)

        metrics = compute_gzsl_metrics(
            seen_y_true=seen_y_true,
            seen_y_pred=seen_y_pred,
            unseen_y_true=unseen_y_true,
            unseen_y_pred_gzsl=unseen_y_pred_gzsl,
            seen_classes=[0, 1],
            unseen_classes=[2, 3],
            unseen_y_pred_zsl=unseen_y_pred_zsl,
        )

        expected_s = 5.0 / 6.0
        expected_u = 7.0 / 12.0
        expected_h = 2.0 * expected_s * expected_u / (expected_s + expected_u)
        expected_zsl = (1.0 + 2.0 / 3.0) / 2.0

        self.assertAlmostEqual(metrics["S"], expected_s, places=7)
        self.assertAlmostEqual(metrics["U"], expected_u, places=7)
        self.assertAlmostEqual(metrics["H"], expected_h, places=7)
        self.assertAlmostEqual(metrics["ZSL"], expected_zsl, places=7)

    def test_no_test_class_leakage_assertion(self) -> None:
        """Training/tuning indices must never overlap with held-out test unseen classes."""
        train_classes = np.array([0, 1, 2, 3])
        val_classes = np.array([4, 5])
        test_unseen_classes = np.array([6, 7])

        # Clean split passes
        assert_no_test_leakage(train_classes, val_classes, test_unseen_classes)

        # Leaked into training raises AssertionError
        with self.assertRaises(AssertionError):
            assert_no_test_leakage(
                np.array([0, 1, 6]), val_classes, test_unseen_classes
            )

        # Leaked into validation/tuning raises AssertionError
        with self.assertRaises(AssertionError):
            assert_no_test_leakage(
                train_classes, np.array([4, 7]), test_unseen_classes
            )


if __name__ == "__main__":
    unittest.main()

