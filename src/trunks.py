"""Warm-start trunk samplers: T-real, T-gauss, T-noise, and T-real-sim."""

from typing import Optional, Tuple
import numpy as np
import torch
from sklearn.covariance import LedoitWolf

from src.diffusion import CosineSchedule


def sample_trunk_real(
    x_seen_anc: torch.Tensor,
    y_seen_anc: torch.Tensor,
    n_samples: int,
    t_h: int,
    schedule: CosineSchedule,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """T-real: pick seen-descendant features uniformly at random and noise to t_h.

    Returns (x_{t_h}, source_class_labels).
    """
    n_avail = x_seen_anc.shape[0]
    idx = torch.randint(0, n_avail, (n_samples,), generator=generator, device=x_seen_anc.device)
    x0 = x_seen_anc[idx]
    src_y = y_seen_anc[idx]
    if t_h <= 0:
        return x0.clone(), src_y
    noise = torch.randn(x0.shape, generator=generator, device=x0.device, dtype=x0.dtype)
    xt, _ = schedule.q_sample(x0, t_h, noise=noise)
    return xt, src_y


def sample_trunk_real_sim(
    x_seen_anc: torch.Tensor,
    y_seen_anc: torch.Tensor,
    attr_seen_map: torch.Tensor,
    attr_unseen: torch.Tensor,
    n_samples: int,
    t_h: int,
    schedule: CosineSchedule,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """T-real-sim: pick seen-descendant features from the seen class closest in cosine attr."""
    unique_classes = torch.unique(y_seen_anc)
    cls_attrs = attr_seen_map[unique_classes]
    cls_norm = cls_attrs / torch.clamp(cls_attrs.norm(dim=-1, keepdim=True), min=1e-8)
    u_norm = attr_unseen / torch.clamp(attr_unseen.norm(), min=1e-8)
    sims = torch.matmul(cls_norm, u_norm)
    best_cls = unique_classes[torch.argmax(sims)]

    mask = y_seen_anc == best_cls
    x_sub = x_seen_anc[mask]
    y_sub = y_seen_anc[mask]
    return sample_trunk_real(x_sub, y_sub, n_samples, t_h, schedule, generator=generator)


def fit_gauss_trunk_params(x_seen_anc: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """Fit empirical mean and Ledoit-Wolf shrinkage covariance on seen-ancestor features."""
    x_np = x_seen_anc.detach().cpu().numpy().astype(np.float64)
    mu = x_np.mean(axis=0)
    if x_np.shape[0] < 2:
        cov = np.eye(x_np.shape[1], dtype=np.float64) * 1e-4
    else:
        lw = LedoitWolf(assume_centered=False).fit(x_np)
        cov = lw.covariance_
    return mu, cov


def sample_trunk_gauss(
    x_seen_anc: torch.Tensor,
    n_samples: int,
    t_h: int,
    schedule: CosineSchedule,
    cached_params: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """T-gauss: draw x_{t_h} ~ N(sqrt(ab) mu_a, ab Sigma_a + (1 - ab) I)."""
    mu, cov = fit_gauss_trunk_params(x_seen_anc) if cached_params is None else cached_params
    ab = float(schedule.alpha_bar[t_h].item())
    mean_t = np.sqrt(ab) * mu
    cov_t = ab * cov + (1.0 - ab) * np.eye(mu.shape[0], dtype=np.float64)
    # Symmetrize and add tiny jitter for numerical stability
    cov_t = 0.5 * (cov_t + cov_t.T) + 1e-7 * np.eye(mu.shape[0], dtype=np.float64)
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(cov_t)
    z = rng.standard_normal((n_samples, mu.shape[0]))
    samples = mean_t[None, :] + z @ L.T
    return torch.from_numpy(samples.astype(np.float32)).to(x_seen_anc.device)


def sample_trunk_noise(
    n_samples: int,
    dim: int,
    device: Optional[torch.device] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """T-noise: draw x_T ~ N(0, I)."""
    return torch.randn((n_samples, dim), generator=generator, device=device, dtype=torch.float32)

