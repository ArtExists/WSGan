"""Unit tests for tree utilities, trunks, and split-time estimators."""

import unittest
import numpy as np
import torch

from src.diffusion import CosineSchedule
from src.split_time import estimate_split_e_cls, estimate_split_e_com
from src.tree import ClassTree
from src.trunks import sample_trunk_gauss, sample_trunk_noise, sample_trunk_real, sample_trunk_real_sim


class TestTreeAndTrunks(unittest.TestCase):
    def setUp(self) -> None:
        # Simple 3-level tree:
        # root -> fam0, fam1
        # fam0 -> sp0 (seen), sp1 (seen), sp2 (unseen)
        # fam1 -> sp3 (seen), sp4 (unseen)
        nodes = {
            "root": {"parent": None, "depth": 0},
            "fam0": {"parent": "root", "depth": 1},
            "fam1": {"parent": "root", "depth": 1},
            "sp0": {"parent": "fam0", "depth": 2},
            "sp1": {"parent": "fam0", "depth": 2},
            "sp2": {"parent": "fam0", "depth": 2},
            "sp3": {"parent": "fam1", "depth": 2},
            "sp4": {"parent": "fam1", "depth": 2},
        }
        self.tree = ClassTree(nodes)
        self.seen = {"sp0", "sp1", "sp3"}

    def test_deepest_seen_ancestor_and_descendants(self) -> None:
        anc_sp2, depth_sp2 = self.tree.deepest_seen_ancestor("sp2", self.seen)
        self.assertEqual(anc_sp2, "fam0")
        self.assertEqual(depth_sp2, 1)

        desc_fam0 = self.tree.seen_descendants("fam0", self.seen)
        self.assertEqual(set(desc_fam0), {"sp0", "sp1"})

        # fam1 has only 1 seen descendant (sp3) -> still valid as seen ancestor,
        # while split-time inheritance falls back to root (which has 2 seen children).
        anc_sp4, depth_sp4 = self.tree.deepest_seen_ancestor("sp4", self.seen)
        self.assertEqual(anc_sp4, "fam1")
        self.assertEqual(depth_sp4, 1)

        split_node = self.tree.nearest_splitting_ancestor("fam1", self.seen)
        self.assertEqual(split_node, "root")

    def test_trunks_shapes_and_stats(self) -> None:
        torch.manual_seed(0)
        np.random.seed(0)
        sched = CosineSchedule(T=1000)
        d = 16
        x_seen = torch.randn(60, d) + 2.0
        attr_seen = torch.randn(3, 8)
        y_seen = torch.tensor([0] * 20 + [1] * 20 + [2] * 20)
        attr_unseen = attr_seen[1].clone()

        t_h = 300
        out_real, src_idx = sample_trunk_real(x_seen, y_seen, n_samples=50, t_h=t_h, schedule=sched)
        self.assertEqual(out_real.shape, (50, d))
        self.assertEqual(src_idx.shape, (50,))

        out_gauss = sample_trunk_gauss(x_seen, n_samples=50, t_h=t_h, schedule=sched)
        self.assertEqual(out_gauss.shape, (50, d))

        out_noise = sample_trunk_noise(n_samples=50, dim=d)
        self.assertEqual(out_noise.shape, (50, d))

        out_sim, sim_src = sample_trunk_real_sim(
            x_seen, y_seen, attr_seen, attr_unseen, n_samples=50, t_h=t_h, schedule=sched
        )
        self.assertEqual(out_sim.shape, (50, d))
        self.assertTrue(torch.all(sim_src == 1))

    def test_e_cls_monotonic_separation(self) -> None:
        """Well-separated children must yield a clear intermediate split time t_a."""
        np.random.seed(1)
        torch.manual_seed(1)
        sched = CosineSchedule(T=1000)
        d = 16
        x0 = torch.cat(
            [
                torch.randn(80, d) * 0.2 + 0.5,
                torch.randn(80, d) * 0.2 - 0.5,
            ],
            dim=0,
        )
        child_labels = np.array([0] * 80 + [1] * 80)
        t_a, curve = estimate_split_e_cls(
            x0, child_labels, sched, n_grid=20, delta=0.05, seed=0
        )
        self.assertGreater(t_a, 100)
        self.assertLess(t_a, 1000)
        self.assertEqual(len(curve["t"]), 20)
        self.assertGreater(curve["bal_acc"][0], 0.95)
        self.assertLess(curve["bal_acc"][-1], 0.60)


class TestPhase3Fixes(unittest.TestCase):
    def test_e_cls_guard_small_node_without_signal(self) -> None:
        """A ~75-sample, 2-child node with no class signal must be 'undecided' everywhere."""
        from src.split_time import estimate_split_e_cls

        sched = CosineSchedule(T=1000)
        g = torch.Generator().manual_seed(0)
        x = torch.randn(76, 128, generator=g)
        y = np.repeat([0, 1], 38)
        t_a, curve = estimate_split_e_cls(
            x, y, sched, n_grid=8, seed=0, backend="torch", n_noise_draws=3, null_z=1.645
        )
        self.assertGreater(curve["margin"], 0.05)  # SE term dominates delta at this size
        self.assertEqual(t_a, int(curve["t"][0]))

    def test_e_cls_guard_keeps_real_split(self) -> None:
        """With a clear class signal, the guarded estimator still finds a split inside the grid."""
        from src.split_time import estimate_split_e_cls

        sched = CosineSchedule(T=1000)
        g = torch.Generator().manual_seed(1)
        y = np.repeat([0, 1], 40)
        x = torch.randn(80, 64, generator=g) * 0.3
        x[:, 0] += torch.from_numpy(np.where(y == 0, -3.0, 3.0)).float()
        t_a, curve = estimate_split_e_cls(
            x, y, sched, n_grid=12, seed=0, backend="torch", n_noise_draws=3, null_z=1.645
        )
        self.assertGreater(t_a, int(curve["t"][0]))
        self.assertLess(t_a, int(curve["t"][-1]))

    def test_gauss_trunk_moments(self) -> None:
        """T-gauss samples have mean sqrt(ab) mu and covariance ab Sigma + (1 - ab) I."""
        from src.trunks import fit_gauss_trunk_params

        sched = CosineSchedule(T=1000)
        g = torch.Generator().manual_seed(2)
        A = torch.randn(5, 5, generator=g)
        x = torch.randn(400, 5, generator=g) @ A + 2.0
        params = fit_gauss_trunk_params(x)
        mu, cov = params[0], params[1]
        t_h = 600
        ab = float(sched.alpha_bar[t_h])
        s = sample_trunk_gauss(x, 200000, t_h, sched, cached_params=params, seed=0).double().numpy()
        np.testing.assert_allclose(s.mean(0), np.sqrt(ab) * mu, atol=0.03)
        np.testing.assert_allclose(np.cov(s, rowvar=False), ab * cov + (1 - ab) * np.eye(5), atol=0.05)


if __name__ == "__main__":
    unittest.main()

