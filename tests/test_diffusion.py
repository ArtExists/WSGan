"""Unit tests for diffusion schedule, q_sample, and exact-score DDIM on toy GMM."""

import unittest
import numpy as np
import torch

from src.diffusion import CosineSchedule, ddim_sample
from src.toy_gmm import HierarchicalGMM, wasserstein2_gaussian


class TestDiffusion(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        np.random.seed(42)
        self.schedule = CosineSchedule(T=1000)

    def test_q_sample_mean_and_variance(self) -> None:
        """Forward-noise empirical mean and variance must match closed-form q(x_t | x_0)."""
        d = 32
        n_samples = 4000
        x0 = torch.randn(1, d).expand(n_samples, d).clone()

        for t_val in [50, 250, 500, 850]:
            t = torch.full((n_samples,), t_val, dtype=torch.long)
            xt, eps = self.schedule.q_sample(x0, t)

            alpha_bar = self.schedule.alpha_bar[t_val].item()
            expected_mean = np.sqrt(alpha_bar) * x0[0].numpy()
            expected_var = 1.0 - alpha_bar

            emp_mean = xt.mean(dim=0).numpy()
            emp_var = xt.var(dim=0, unbiased=True).mean().item()

            np.testing.assert_allclose(emp_mean, expected_mean, atol=0.06, rtol=0.0)
            self.assertAlmostEqual(emp_var, expected_var, delta=0.04)
            self.assertEqual(eps.shape, xt.shape)

    def test_ddim_round_trip_exact_score_toy(self) -> None:
        """DDIM with exact score on toy GMM must recover target species distribution."""
        gmm = HierarchicalGMM(
            n_families=4,
            n_species_per_family=3,
            dim=16,
            delta1=4.0,
            delta2=1.2,
            sigma0=0.25,
            seed=0,
        )
        target_cls = 0
        true_mean = gmm.species_means[target_cls]
        true_cov = (gmm.sigma0 ** 2) * np.eye(gmm.dim)

        def eps_fn(x: torch.Tensor, t: torch.Tensor, cond=None) -> torch.Tensor:
            return gmm.exact_eps_conditional(x, t, self.schedule, class_idx=target_cls)

        n_gen = 800
        x_T = torch.randn(n_gen, gmm.dim)
        x_gen = ddim_sample(
            eps_fn=eps_fn,
            schedule=self.schedule,
            x_start=x_T,
            t_start=self.schedule.T,
            num_steps=50,
            eta=0.0,
        )

        gen_np = x_gen.numpy()
        gen_mean = gen_np.mean(axis=0)
        gen_cov = np.cov(gen_np, rowvar=False)

        mean_err = np.linalg.norm(gen_mean - true_mean)
        self.assertLess(mean_err, 0.15)

        w2 = wasserstein2_gaussian(gen_mean, gen_cov, true_mean, true_cov)
        self.assertLess(w2, 0.35)


class TestTorchProbe(unittest.TestCase):
    def test_torch_probe_matches_sklearn_logreg(self):
        """The GPU L-BFGS probe used for real features must agree with sklearn's LogisticRegression."""
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from src.split_time import _fit_predict_logreg_torch

        rng = np.random.default_rng(0)
        means = rng.normal(size=(3, 20)) * 0.8
        y = np.repeat(np.arange(3), 80)
        x = (means[y] + rng.normal(size=(240, 20))).astype(np.float32)
        tr, te = np.arange(0, 240, 2), np.arange(1, 240, 2)
        sk = LogisticRegression(max_iter=1000).fit(x[tr], y[tr]).predict(x[te])
        tp = _fit_predict_logreg_torch(
            torch.from_numpy(x[tr]), torch.from_numpy(y[tr]), torch.from_numpy(x[te]), 3, max_iter=500
        )
        assert np.mean(sk == tp) >= 0.97


if __name__ == "__main__":
    unittest.main()
