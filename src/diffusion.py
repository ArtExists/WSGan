"""Cosine diffusion schedule, forward sampling, and DDIM reverse sampling with CFG."""

from typing import Callable, List, Optional, Tuple, Union
import numpy as np
import torch


class CosineSchedule:
    """Variance-preserving cosine noise schedule for t in {0, 1, ..., T}."""

    def __init__(self, T: int = 1000, s: float = 0.008) -> None:
        self.T = int(T)
        self.s = float(s)

        t = torch.arange(0, self.T + 1, dtype=torch.float64)
        f_t = torch.cos(((t / self.T + self.s) / (1.0 + self.s)) * (np.pi / 2.0)) ** 2
        alpha_bar = f_t / f_t[0]
        alpha_bar[0] = 1.0
        alpha_bar[1:] = torch.clamp(alpha_bar[1:], min=1e-5, max=0.99999)

        self.alpha_bar = alpha_bar.to(torch.float32)
        self.sqrt_alpha_bar = torch.sqrt(self.alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - self.alpha_bar)

        # Log-SNR defined on t in {1, ..., T}
        self.log_snr_table = torch.log(self.alpha_bar[1:] / (1.0 - self.alpha_bar[1:]))

    def to(self, device: torch.device) -> "CosineSchedule":
        self.alpha_bar = self.alpha_bar.to(device)
        self.sqrt_alpha_bar = self.sqrt_alpha_bar.to(device)
        self.sqrt_one_minus_alpha_bar = self.sqrt_one_minus_alpha_bar.to(device)
        self.log_snr_table = self.log_snr_table.to(device)
        return self

    def log_snr(self, t: Union[int, torch.Tensor]) -> Union[float, torch.Tensor]:
        """Return log-SNR = log(alpha_bar / (1 - alpha_bar)) for t in [1, T]."""
        if isinstance(t, (int, np.integer)):
            t_idx = int(np.clip(t, 1, self.T)) - 1
            return float(self.log_snr_table[t_idx].item())
        t_idx = torch.clamp(t.long(), 1, self.T) - 1
        return self.log_snr_table.to(t.device)[t_idx]

    def t_from_log_snr(self, lam: float) -> int:
        """Return nearest integer timestep in [1, T] matching log-SNR `lam`."""
        diffs = torch.abs(self.log_snr_table.cpu() - float(lam))
        return int(torch.argmin(diffs).item()) + 1

    def scale_t_by_log_snr(self, t_a: int, scale: float) -> int:
        """Shift split time t_a by noise-std factor `scale` on the log-SNR scale.

        Since noise-to-signal std is sigma = exp(-log_snr / 2), scaling sigma by
        `scale` corresponds to log_snr_h = log_snr_a - 2 * log(scale).
        """
        lam_a = self.log_snr(t_a)
        lam_h = lam_a - 2.0 * float(np.log(scale))
        return self.t_from_log_snr(lam_h)

    def log_snr_grid(self, n_levels: int, t_min: int = 1, t_max: Optional[int] = None) -> np.ndarray:
        """Return integer timesteps evenly spaced in log-SNR from low to high noise."""
        t_hi = self.T if t_max is None else int(t_max)
        lam_hi = self.log_snr(t_min)
        lam_lo = self.log_snr(t_hi)
        lams = np.linspace(lam_hi, lam_lo, n_levels)
        ts = np.array([self.t_from_log_snr(float(l)) for l in lams], dtype=np.int64)
        # Ensure strictly non-decreasing integers spanning [t_min, t_hi]
        ts[0] = max(t_min, ts[0])
        ts[-1] = min(t_hi, ts[-1])
        return ts

    def q_sample(
        self,
        x0: torch.Tensor,
        t: Union[int, torch.Tensor],
        noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample x_t ~ q(x_t | x_0) = N(sqrt(alpha_bar_t) x_0, (1 - alpha_bar_t) I)."""
        if noise is None:
            noise = torch.randn_like(x0)
        if isinstance(t, (int, np.integer)):
            t_tensor = torch.full((x0.shape[0],), int(t), device=x0.device, dtype=torch.long)
        else:
            t_tensor = t.to(x0.device).long()

        s_ab = self.sqrt_alpha_bar.to(x0.device)[t_tensor].unsqueeze(-1)
        s_omab = self.sqrt_one_minus_alpha_bar.to(x0.device)[t_tensor].unsqueeze(-1)
        xt = s_ab * x0 + s_omab * noise
        return xt, noise


def build_ddim_timesteps(t_start: int, num_steps: int, T: int) -> List[Tuple[int, int]]:
    """Build descending (t, t_prev) pairs from t_start down to 0.

    Uses steps proportional to t_start / T so step size stays uniform across
    different handover times while NFE scales linearly with t_start.
    """
    t_start = int(t_start)
    if t_start <= 0:
        return []
    if t_start == T and num_steps < T:
        # Match standard DDIM stride range(0, T, T // num_steps): avoids singular cos(pi/2)=0 at t=T.
        t_start = max(1, T - max(1, T // num_steps))
    n_eff = max(1, int(round(num_steps * (t_start / float(T)))))
    if n_eff == 1:
        return [(t_start, 0)]

    grid = np.linspace(t_start, 1, n_eff)
    steps: List[int] = []
    for val in grid:
        t_int = int(round(float(val)))
        if not steps or t_int < steps[-1]:
            steps.append(t_int)
    if steps[0] != t_start:
        steps[0] = t_start
    if steps[-1] != 1 and t_start > 1:
        if steps[-1] > 1:
            steps.append(1)

    pairs = []
    for i, t_cur in enumerate(steps):
        t_prev = steps[i + 1] if i + 1 < len(steps) else 0
        pairs.append((t_cur, t_prev))
    return pairs


@torch.no_grad()
def ddim_sample(
    eps_fn: Callable[[torch.Tensor, torch.Tensor, Optional[torch.Tensor]], torch.Tensor],
    schedule: CosineSchedule,
    x_start: torch.Tensor,
    t_start: int,
    num_steps: int = 50,
    eta: float = 0.0,
    cond: Optional[torch.Tensor] = None,
    guidance_scale: float = 0.0,
    return_nfe: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, int]]:
    """Run DDIM reverse sampling from `t_start` down to 0.

    `eps_fn(x, t, cond)` must accept `cond=None` for unconditional evaluation
    whenever `guidance_scale != 0.0` and `cond is not None`.
    """
    if t_start <= 0:
        return (x_start.clone(), 0) if return_nfe else x_start.clone()

    device = x_start.device
    alpha_bar = schedule.alpha_bar.to(device)
    pairs = build_ddim_timesteps(t_start, num_steps, schedule.T)

    x = x_start.clone()
    nfe = 0
    use_cfg = cond is not None and abs(float(guidance_scale)) > 1e-12

    for t_cur, t_prev in pairs:
        t_batch = torch.full((x.shape[0],), t_cur, device=device, dtype=torch.long)
        if use_cfg:
            eps_c = eps_fn(x, t_batch, cond)
            eps_u = eps_fn(x, t_batch, None)
            eps = eps_u + (1.0 + float(guidance_scale)) * (eps_c - eps_u)
            nfe += 2
        else:
            eps = eps_fn(x, t_batch, cond)
            nfe += 1

        ab_t = alpha_bar[t_cur]
        ab_prev = alpha_bar[t_prev]

        x0_pred = (x - torch.sqrt(1.0 - ab_t) * eps) / torch.sqrt(ab_t)

        if t_prev == 0:
            x = x0_pred
            break

        if eta > 0.0:
            sigma = (
                eta
                * torch.sqrt((1.0 - ab_prev) / (1.0 - ab_t))
                * torch.sqrt(torch.clamp(1.0 - ab_t / ab_prev, min=0.0))
            )
            noise = torch.randn_like(x)
        else:
            sigma = torch.tensor(0.0, device=device, dtype=x.dtype)
            noise = 0.0

        dir_xt = torch.sqrt(torch.clamp(1.0 - ab_prev - sigma ** 2, min=0.0)) * eps
        x = torch.sqrt(ab_prev) * x0_pred + dir_xt + sigma * noise

    return (x, nfe) if return_nfe else x

