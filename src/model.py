"""MLP epsilon-predictor denoiser with sinusoidal time and attribute conditioning."""

import math
from typing import Optional
import torch
import torch.nn as nn


def sinusoidal_time_embedding(t: torch.Tensor, dim: int = 128) -> torch.Tensor:
    """Create sinusoidal timestep embeddings of shape (B, dim)."""
    half = dim // 2
    device = t.device
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / max(half - 1, 1)
    )
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class ResidualMLPBlock(nn.Module):
    """Pre-norm residual block with LayerNorm and SiLU."""

    def __init__(self, width: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(width, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class FeatureDenoiserMLP(nn.Module):
    """Attribute-conditioned MLP epsilon-predictor for ZSL feature diffusion.

    Input concatenation: [x_t, sinusoidal(t), attr_emb].
    Uses a learned null embedding when `attr` is None or masked out for CFG.
    """

    def __init__(
        self,
        feature_dim: int,
        attr_dim: int,
        hidden_dim: int = 1024,
        n_blocks: int = 4,
        time_dim: int = 128,
        attr_emb_dim: int = 256,
        dropout: float = 0.0,
        use_x_skip: bool = True,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.attr_dim = attr_dim
        self.time_dim = time_dim
        self.attr_emb_dim = attr_emb_dim
        self.use_x_skip = use_x_skip

        self.attr_mlp = nn.Sequential(
            nn.Linear(attr_dim, attr_emb_dim),
            nn.SiLU(),
            nn.Linear(attr_emb_dim, attr_emb_dim),
        )
        self.null_attr_emb = nn.Parameter(torch.zeros(1, attr_emb_dim))

        in_dim = feature_dim + time_dim + attr_emb_dim
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [ResidualMLPBlock(hidden_dim, dropout=dropout) for _ in range(n_blocks)]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_act = nn.SiLU()
        self.out_proj = nn.Linear(hidden_dim, feature_dim)
        if self.use_x_skip:
            # Time-gated identity skip prevents rank-bottleneck collapse when hidden_dim < feature_dim.
            self.t_skip_gate = nn.Sequential(
                nn.Linear(time_dim, 64),
                nn.SiLU(),
                nn.Linear(64, 1),
            )

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        attr: Optional[torch.Tensor] = None,
        drop_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz = x_t.shape[0]
        t_emb = sinusoidal_time_embedding(t, self.time_dim)

        if attr is None:
            a_emb = self.null_attr_emb.expand(bsz, -1)
        else:
            a_emb = self.attr_mlp(attr)
            if drop_mask is not None:
                null_expand = self.null_attr_emb.expand(bsz, -1)
                mask = drop_mask.view(bsz, 1).bool()
                a_emb = torch.where(mask, null_expand, a_emb)

        h = torch.cat([x_t, t_emb, a_emb], dim=-1)
        h = self.in_proj(h)
        for block in self.blocks:
            h = block(h)
        h = self.out_act(self.out_norm(h))
        out = self.out_proj(h)
        if self.use_x_skip:
            out = self.t_skip_gate(t_emb) * x_t + out
        return out

