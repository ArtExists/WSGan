"""Unit tests for Task E capture diagnostic and Task F non-Gaussian toy variants."""

import unittest
import numpy as np
import torch

from src.diagnostics import nearest_seen_sibling_by_mean, sibling_capture_rate
from src.diffusion import CosineSchedule, ddim_sample
from src.gzsl import train_linear_classifier
from src.toy_gmm import HierarchicalGMM, empirical_wasserstein2
from src.trunks import sample_trunk_real


class TestCaptureAndVariants(unittest.TestCase):
    def test_capture_measured_on_generated_outputs_not_noised_trunk(self) -> None:
        """Capture must reflect t=0 generated outputs, not the t_h noised trunk."""
        torch.manual_seed(0)
        np.random.seed(0)
        sched = CosineSchedule(T=1000)
        gmm = HierarchicalGMM(
            n_families=2, n_species_per_family=3, dim=16, delta1=6.0, delta2=2.0, sigma0=0.2, seed=0
        )
        x_seen, y_seen = gmm.sample_dataset(gmm.seen_classes, 150, seed=0)
        seen_clf = train_linear_classifier(
            x_seen, y_seen, num_classes=gmm.n_classes, epochs=80, lr=1e-2, seed=0
        )

        # Pick unseen class u=0 in family 0; seen siblings are {1, 2}
        u = 0
        fam0_seen = [c for c in gmm.seen_classes if gmm.species_family[c] == 0]
        mask = torch.isin(y_seen, torch.tensor(fam0_seen))
        x_anc, y_anc = x_seen[mask], y_seen[mask]

        # At t_h=750, the noised trunk has lost much of its source signal (cap_trunk < 0.80),
        # DDIM conditioned on u stays near ~0.65, while DDIM conditioned on s0 reconstructs
        # s0 at t=0 (>0.95) -> proving capture reflects generated outputs at t=0, not x_trunk.
        x_trunk, src_y = sample_trunk_real(x_anc, y_anc, n_samples=200, t_h=750, schedule=sched)
        x_gen_u = ddim_sample(
            eps_fn=lambda x, t, cond=None: gmm.exact_eps_conditional(x, t, sched, u),
            schedule=sched,
            x_start=x_trunk,
            t_start=750,
            num_steps=50,
            eta=0.0,
        )
        # Reconstruct toward s0 at t=0
        s0 = int(fam0_seen[0])
        x_gen_s0 = ddim_sample(
            eps_fn=lambda x, t, cond=None: gmm.exact_eps_conditional(x, t, sched, s0),
            schedule=sched,
            x_start=x_trunk,
            t_start=750,
            num_steps=50,
            eta=0.0,
        )

        cap_trunk = sibling_capture_rate(
            x_trunk, seen_clf, src_y=src_y, seen_classes=gmm.seen_classes
        )["exact_source_capture"]
        cap_gen_u = sibling_capture_rate(
            x_gen_u, seen_clf, src_y=src_y, seen_classes=gmm.seen_classes
        )["exact_source_capture"]
        cap_gen_s0 = sibling_capture_rate(
            x_gen_s0, seen_clf, src_y=torch.full_like(src_y, s0), seen_classes=gmm.seen_classes
        )["exact_source_capture"]

        self.assertLess(cap_trunk, 0.85)
        self.assertLess(cap_gen_u, 0.85)
        self.assertGreater(cap_gen_s0, 0.95)
        self.assertGreater(cap_gen_s0 - cap_gen_u, 0.20)

    def test_nearest_seen_sibling_by_mean(self) -> None:
        means = {
            1: np.array([1.0, 0.0]),
            2: np.array([3.0, 0.0]),
        }
        target = np.array([1.2, 0.1])
        self.assertEqual(nearest_seen_sibling_by_mean(target, means), 1)

    def test_nongaussian_variants_and_empirical_w2(self) -> None:
        gmm_aniso = HierarchicalGMM(
            n_families=4, n_species_per_family=3, dim=32, variant="anisotropic", seed=0
        )
        x_a, _ = gmm_aniso.sample_dataset([0], 200, seed=1)
        self.assertEqual(x_a.shape, (200, 32))

        gmm_t = HierarchicalGMM(
            n_families=4, n_species_per_family=3, dim=32, variant="student_t", student_df=5.0, seed=0
        )
        x_t1, _ = gmm_t.sample_dataset([0], 150, seed=1)
        x_t2, _ = gmm_t.sample_dataset([0], 150, seed=2)
        w2_same = empirical_wasserstein2(x_t1.numpy(), x_t2.numpy())
        x_other, _ = gmm_t.sample_dataset([1], 150, seed=3)
        w2_diff = empirical_wasserstein2(x_t1.numpy(), x_other.numpy())
        self.assertLess(w2_same, w2_diff)


if __name__ == "__main__":
    unittest.main()

