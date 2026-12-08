"""3-level hierarchical mixture with exact score (isotropic) and non-Gaussian variants."""

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
from scipy.linalg import sqrtm
from scipy.optimize import linear_sum_assignment

from src.diffusion import CosineSchedule
from src.tree import ClassTree


def wasserstein2_gaussian(
    mu1: np.ndarray,
    cov1: np.ndarray,
    mu2: np.ndarray,
    cov2: np.ndarray,
) -> float:
    """Exact 2-Wasserstein distance W2(N(mu1, cov1), N(mu2, cov2))."""
    mean_sq = float(np.sum((mu1 - mu2) ** 2))
    # Fast exact path when cov2 is isotropic (c * I)
    diag0 = float(cov2[0, 0])
    if np.allclose(cov2, diag0 * np.eye(cov2.shape[0]), atol=1e-10):
        eigvals = np.linalg.eigvalsh(0.5 * (cov1 + cov1.T))
        eigvals = np.clip(eigvals, 0.0, None)
        s0 = float(np.sqrt(max(diag0, 0.0)))
        bures_sq = float(np.sum((np.sqrt(eigvals) - s0) ** 2))
        return float(np.sqrt(max(0.0, mean_sq + bures_sq)))

    s2 = sqrtm(cov2)
    if np.iscomplexobj(s2):
        s2 = s2.real
    mid = s2 @ cov1 @ s2
    sqrt_mid = sqrtm(mid)
    if np.iscomplexobj(sqrt_mid):
        sqrt_mid = sqrt_mid.real
    bures_sq = float(np.trace(cov1) + np.trace(cov2) - 2.0 * np.trace(sqrt_mid))
    return float(np.sqrt(max(0.0, mean_sq + bures_sq)))


def empirical_wasserstein2(x: np.ndarray, y: np.ndarray) -> float:
    """Exact empirical 2-Wasserstein distance between two equal-size point clouds."""
    n = x.shape[0]
    m = y.shape[0]
    if n != m:
        k = min(n, m)
        x = x[:k]
        y = y[:k]
    x2 = np.sum(x ** 2, axis=1, keepdims=True)
    y2 = np.sum(y ** 2, axis=1, keepdims=True).T
    cost = np.clip(x2 + y2 - 2.0 * (x @ y.T), 0.0, None)
    row_ind, col_ind = linear_sum_assignment(cost)
    return float(np.sqrt(np.mean(cost[row_ind, col_ind])))


class HierarchicalGMM:
    """3-level hierarchical mixture: Root -> Families -> Species.

    Variants:
      - 'isotropic': isotropic Gaussian noise N(mu, sigma0^2 I). Exact closed-form score.
      - 'anisotropic': Gaussian with `n_high_var` high-variance directions (std `sigma_hi`)
        and remaining low-variance directions (std `sigma_lo`), rotated per species.
      - 'student_t': heavy-tailed multivariate Student-t (df=`student_df`) with scale `sigma0`.
    """

    def __init__(
        self,
        n_families: int = 4,
        n_species_per_family: int = 3,
        dim: int = 64,
        delta1: float = 6.0,
        delta2: float = 1.2,
        sigma0: float = 0.25,
        variant: str = "isotropic",
        n_high_var: int = 5,
        sigma_hi: float = 0.70,
        sigma_lo: float = 0.12,
        student_df: float = 5.0,
        seed: int = 0,
    ) -> None:
        if variant not in ("isotropic", "anisotropic", "student_t"):
            raise ValueError(f"Unknown variant: {variant}")
        self.n_families = n_families
        self.n_species_per_family = n_species_per_family
        self.n_classes = n_families * n_species_per_family
        self.dim = dim
        self.delta1 = delta1
        self.delta2 = delta2
        self.sigma0 = sigma0
        self.variant = variant
        self.n_high_var = n_high_var
        self.sigma_hi = sigma_hi
        self.sigma_lo = sigma_lo
        self.student_df = student_df

        rng = np.random.default_rng(seed)
        q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
        fam_radius = delta1 / np.sqrt(2.0)
        self.family_means = np.stack([fam_radius * q[:, f] for f in range(n_families)], axis=0)

        sp_basis = q[:, n_families : n_families + n_species_per_family]
        raw = np.eye(n_species_per_family) - (1.0 / n_species_per_family)
        sp_offsets_local = raw * (delta2 / np.sqrt(2.0))
        self.species_offsets = sp_offsets_local @ sp_basis.T

        self.species_means = np.zeros((self.n_classes, dim), dtype=np.float64)
        self.species_family = np.zeros(self.n_classes, dtype=np.int64)
        self.species_local_idx = np.zeros(self.n_classes, dtype=np.int64)
        self.seen_classes: List[int] = []
        self.unseen_classes: List[int] = []

        self.attr_dim = n_families + n_species_per_family
        self.class_attrs = np.zeros((self.n_classes, self.attr_dim), dtype=np.float32)

        for f in range(n_families):
            unseen_k = f % n_species_per_family
            for k in range(n_species_per_family):
                cid = f * n_species_per_family + k
                self.species_means[cid] = self.family_means[f] + self.species_offsets[k]
                self.species_family[cid] = f
                self.species_local_idx[cid] = k
                if k == unseen_k:
                    self.unseen_classes.append(cid)
                else:
                    self.seen_classes.append(cid)

                fam_oh = np.zeros(n_families, dtype=np.float32)
                fam_oh[f] = 1.0
                sp_oh = np.zeros(n_species_per_family, dtype=np.float32)
                sp_oh[k] = 1.0
                self.class_attrs[cid] = np.concatenate([fam_oh, sp_oh])

        # Species-specific covariance matrices / Cholesky factors for non-isotropic variants
        self.species_covs: Dict[int, np.ndarray] = {}
        self.species_chols: Dict[int, np.ndarray] = {}
        if variant == "anisotropic":
            stds = np.full(dim, sigma_lo, dtype=np.float64)
            stds[:n_high_var] = sigma_hi
            for cid in range(self.n_classes):
                rot, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
                cov = (rot * (stds ** 2)[None, :]) @ rot.T
                cov = 0.5 * (cov + cov.T)
                self.species_covs[cid] = cov
                self.species_chols[cid] = rot * stds[None, :]
        else:
            cov_iso = (sigma0 ** 2) * np.eye(dim, dtype=np.float64)
            for cid in range(self.n_classes):
                self.species_covs[cid] = cov_iso

        self.class_id_to_name = {c: f"sp_{c}" for c in range(self.n_classes)}
        self.class_name_to_id = {v: k for k, v in self.class_id_to_name.items()}
        self.tree = self._build_tree()

    def _build_tree(self) -> ClassTree:
        nodes: Dict[str, dict] = {"root": {"parent": None, "depth": 0}}
        for f in range(self.n_families):
            fname = f"fam_{f}"
            nodes[fname] = {"parent": "root", "depth": 1}
            for k in range(self.n_species_per_family):
                cid = f * self.n_species_per_family + k
                nodes[f"sp_{cid}"] = {"parent": fname, "depth": 2}
        return ClassTree(nodes)

    def sample_dataset(
        self,
        classes: Sequence[int],
        n_per_class: int,
        seed: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample observations from the specified classes under `self.variant`."""
        rng = np.random.default_rng(seed)
        xs = []
        ys = []
        for c in classes:
            z = rng.standard_normal((n_per_class, self.dim))
            if self.variant == "isotropic":
                pts = self.species_means[c][None, :] + self.sigma0 * z
            elif self.variant == "anisotropic":
                pts = self.species_means[c][None, :] + z @ self.species_chols[c].T
            elif self.variant == "student_t":
                nu = self.student_df
                chi = rng.chisquare(df=nu, size=(n_per_class, 1))
                t_scale = self.sigma0 * np.sqrt((nu - 2.0) / nu)
                pts = self.species_means[c][None, :] + (z / np.sqrt(chi / nu)) * t_scale
            else:
                raise ValueError(self.variant)
            xs.append(pts.astype(np.float32))
            ys.append(np.full(n_per_class, int(c), dtype=np.int64))
        return torch.from_numpy(np.concatenate(xs, axis=0)), torch.from_numpy(np.concatenate(ys, axis=0))

    def exact_eps_mixture(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        schedule: CosineSchedule,
        component_indices: Sequence[int],
    ) -> torch.Tensor:
        """Exact closed-form epsilon(x_t, t) for isotropic Gaussian mixtures."""
        if self.variant != "isotropic":
            raise ValueError(
                f"Exact closed-form score is not available for variant='{self.variant}'; use learned denoiser."
            )
        device = x_t.device
        dtype = x_t.dtype
        ab = schedule.alpha_bar.to(device)[t].unsqueeze(-1)
        s_ab = torch.sqrt(ab)
        s_omab = torch.sqrt(1.0 - ab)
        v_t = ab * (self.sigma0 ** 2) + (1.0 - ab)

        means = torch.tensor(
            self.species_means[list(component_indices)], device=device, dtype=dtype
        )
        if means.shape[0] == 1:
            mu_bar = means[0].unsqueeze(0).expand_as(x_t)
        else:
            m_k = s_ab.unsqueeze(1) * means.unsqueeze(0)
            diff = x_t.unsqueeze(1) - m_k
            sq_dist = torch.sum(diff ** 2, dim=-1)
            logits = -sq_dist / (2.0 * v_t)
            weights = torch.softmax(logits, dim=-1)
            mu_bar = torch.matmul(weights, means)

        return (s_omab / v_t) * (x_t - s_ab * mu_bar)

    def exact_eps_conditional(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        schedule: CosineSchedule,
        class_idx: int,
    ) -> torch.Tensor:
        return self.exact_eps_mixture(x_t, t, schedule, [class_idx])

    def exact_eps_uncond_seen(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        schedule: CosineSchedule,
    ) -> torch.Tensor:
        return self.exact_eps_mixture(x_t, t, schedule, self.seen_classes)

    def analytic_split_times(
        self,
        schedule: CosineSchedule,
        n_grid: int = 50,
        n_mc: int = 3000,
        delta: float = 0.05,
        seed: int = 0,
    ) -> Dict[str, object]:
        """Compute exact Bayes accuracy curves and split times for family and species levels."""
        if self.variant != "isotropic":
            raise ValueError("Analytic closed-form Bayes split only applies to isotropic Gaussian variant.")
        rng = np.random.default_rng(seed)
        ts = schedule.log_snr_grid(n_grid)

        fam0_seen = [c for c in self.seen_classes if self.species_family[c] == 0]
        means_sib = self.species_means[fam0_seen]
        means_all_seen = self.species_means[self.seen_classes]
        fam_of_seen = self.species_family[self.seen_classes]

        acc_species = np.zeros(len(ts), dtype=np.float64)
        acc_family = np.zeros(len(ts), dtype=np.float64)

        z_sib = rng.standard_normal((len(fam0_seen), n_mc // len(fam0_seen), self.dim))
        z_fam = rng.standard_normal((len(self.seen_classes), n_mc // len(self.seen_classes), self.dim))

        for j, t_val in enumerate(ts):
            ab = float(schedule.alpha_bar[int(t_val)].item())
            std_t = np.sqrt(ab * (self.sigma0 ** 2) + (1.0 - ab))

            x_sib = np.sqrt(ab) * means_sib[:, None, :] + std_t * z_sib
            x_sib_flat = x_sib.reshape(-1, self.dim)
            y_sib_true = np.repeat(np.arange(len(fam0_seen)), z_sib.shape[1])
            d2_sib = np.sum((x_sib_flat[:, None, :] - np.sqrt(ab) * means_sib[None, :, :]) ** 2, axis=-1)
            acc_species[j] = np.mean(np.argmin(d2_sib, axis=1) == y_sib_true)

            x_fam = np.sqrt(ab) * means_all_seen[:, None, :] + std_t * z_fam
            x_fam_flat = x_fam.reshape(-1, self.dim)
            y_fam_true = np.repeat(fam_of_seen, z_fam.shape[1])
            d2_all = np.sum(
                (x_fam_flat[:, None, :] - np.sqrt(ab) * means_all_seen[None, :, :]) ** 2,
                axis=-1,
            )
            log_p_sp = -d2_all / (2.0 * (std_t ** 2))
            fam_scores = np.zeros((x_fam_flat.shape[0], self.n_families), dtype=np.float64)
            for f in range(self.n_families):
                cols = fam_of_seen == f
                m = np.max(log_p_sp[:, cols], axis=1, keepdims=True)
                fam_scores[:, f] = m[:, 0] + np.log(np.mean(np.exp(log_p_sp[:, cols] - m), axis=1))
            acc_family[j] = np.mean(np.argmax(fam_scores, axis=1) == y_fam_true)

        def first_below(acc_curve: np.ndarray, chance: float) -> int:
            thresh = chance + delta
            for i in range(len(ts)):
                if np.all(acc_curve[i:] <= thresh):
                    return int(ts[i])
            return int(ts[-1])

        t_species = first_below(acc_species, 1.0 / len(fam0_seen))
        t_family = first_below(acc_family, 1.0 / self.n_families)
        return {
            "t": ts,
            "acc_species": acc_species,
            "acc_family": acc_family,
            "t_species": t_species,
            "t_family": t_family,
        }
