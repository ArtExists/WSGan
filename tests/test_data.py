"""Unit tests for FeatureScaler and xlsa17 data loader (leakage-free)."""

import unittest
from pathlib import Path
import numpy as np

from src.data import FeatureScaler, load_xlsa17_split


class TestDataLoader(unittest.TestCase):
    def test_feature_scaler_stats(self) -> None:
        rng = np.random.default_rng(0)
        x_tr = rng.uniform(0.0, 10.0, size=(200, 16)).astype(np.float32)
        scaler = FeatureScaler().fit(x_tr)
        z_tr = scaler.transform(x_tr).numpy()
        np.testing.assert_allclose(z_tr.mean(axis=0), 0.0, atol=1e-5)
        np.testing.assert_allclose(z_tr.std(axis=0), 1.0, atol=1e-4)

    def test_cub_val_split_no_test_leakage(self) -> None:
        if not Path("data/xlsa17/CUB/res101.mat").exists():
            self.skipTest("xlsa17 CUB not present locally")
        split = load_xlsa17_split("CUB", mode="val")
        self.assertEqual(len(split.seen_classes), 100)
        self.assertEqual(len(split.unseen_classes), 50)
        self.assertEqual(split.x_seen_train.shape[1], 2048)
        self.assertEqual(split.class_attrs.shape, (200, 312))
        self.assertAlmostEqual(float(split.x_seen_train.mean()), 0.0, places=4)
        self.assertAlmostEqual(float(split.x_seen_train.std()), 1.0, delta=0.05)


if __name__ == "__main__":
    unittest.main()

