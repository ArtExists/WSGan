"""Synthetic unseen-feature generation from warm-start trunks."""

from typing import Callable, Dict, Iterable, List, Optional, Tuple
import torch

from src.diffusion import CosineSchedule, ddim_sample
from src.tree import ClassTree
from src.trunks import (
    fit_gauss_trunk_params,
    sample_trunk_gauss,
    sample_trunk_noise,
    sample_trunk_real,
    sample_trunk_real_sim,
)


@torch.no_grad()
def synthesize_unseen_features(
    unseen_classes: Iterable[int],
    class_id_to_name: Dict[int, str],
    class_name_to_id: Dict[str, int],
    seen_class_names: Iterable[str],
    tree: ClassTree,
    split_times: Dict[str, int],
    x_seen: torch.Tensor,
    y_seen: torch.Tensor,
    class_attrs: torch.Tensor,
    eps_fn: Callable[[torch.Tensor, torch.Tensor, Optional[torch.Tensor]], torch.Tensor],
    schedule: CosineSchedule,
    trunk_type: str = "T-real",
    n_per_class: int = 100,
    t_override: Optional[int] = None,
    t_scale: float = 1.0,
    num_steps: int = 50,
    guidance_scale: float = 0.0,
    seed: int = 0,
    gauss_cache: Optional[Dict[str, tuple]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Synthesize `n_per_class` features for each unseen class using the chosen trunk.

    Trunks: T-noise, T-real, T-real-sim, T-gauss, plus the Phase 7 controls
      T-rand-out  x0 from seen classes outside the ancestor's subtree, noised to T-real's t_h
                  (root ancestor: no outside class, falls back to the T-real pool, flagged fallback_root);
      T-noise-th  x_{t_h} ~ N(0, I) started at T-real's t_h (same DDIM step grid as T-real).
    `t_override` fixes one absolute handover for every class.

    Returns (x_synth, y_synth, info_dict). info_dict has mean_nfe, `per_class` (one dict per unseen class:
    class, ancestor, split_node, t_a, t_h, t_start, nfe, fallback_root, source class counts for warm
    starts) and `src_y` (source seen class of each sample, -1 where there is none).
    """
    device = x_seen.device
    seen_set = set(seen_class_names)
    # Pass the same dict across calls (same x_seen) to fit each ancestor's Gaussian only once.
    gauss_cache = {} if gauss_cache is None else gauss_cache
    gen = torch.Generator(device=device).manual_seed(seed)

    xs: List[torch.Tensor] = []
    ys: List[torch.Tensor] = []
    nfes: List[int] = []
    per_class: List[dict] = []
    srcs: List[torch.Tensor] = []

    for u_idx, u_id in enumerate(unseen_classes):
        u_name = class_id_to_name[int(u_id)]
        anc_name, _ = tree.deepest_seen_ancestor(u_name, seen_set)
        split_node = tree.nearest_splitting_ancestor(anc_name, seen_set)
        t_a = split_times[split_node]

        if t_override is not None:
            t_h = int(t_override)
        elif abs(t_scale - 1.0) > 1e-8:
            t_h = schedule.scale_t_by_log_snr(t_a, t_scale)
        else:
            t_h = int(t_a)

        desc_names = tree.seen_descendants(anc_name, seen_set)
        desc_ids = torch.tensor(
            [class_name_to_id[n] for n in desc_names], device=device, dtype=torch.long
        )
        mask = torch.isin(y_seen, desc_ids)
        x_anc = x_seen[mask]
        y_anc = y_seen[mask]

        src = None
        fallback_root = False
        if trunk_type == "T-noise":
            x_start = sample_trunk_noise(n_per_class, x_seen.shape[1], device=device, generator=gen)
            t_start = schedule.T
        elif trunk_type == "T-real":
            x_start, src = sample_trunk_real(x_anc, y_anc, n_per_class, t_h, schedule, generator=gen)
            t_start = t_h
        elif trunk_type == "T-rand-out":
            out_mask = ~mask
            if bool(out_mask.any()):
                x_start, src = sample_trunk_real(
                    x_seen[out_mask], y_seen[out_mask], n_per_class, t_h, schedule, generator=gen
                )
            else:
                # Only the root has every seen class below it.
                assert anc_name == tree.root, f"empty outside pool below non-root ancestor {anc_name}"
                x_start, src = sample_trunk_real(x_anc, y_anc, n_per_class, t_h, schedule, generator=gen)
                fallback_root = True
            t_start = t_h
        elif trunk_type == "T-noise-th":
            x_start = sample_trunk_noise(n_per_class, x_seen.shape[1], device=device, generator=gen)
            t_start = t_h
        elif trunk_type == "T-real-sim":
            x_start, src = sample_trunk_real_sim(
                x_anc, y_anc, class_attrs, class_attrs[u_id], n_per_class, t_h, schedule, generator=gen
            )
            t_start = t_h
        elif trunk_type == "T-gauss":
            if anc_name not in gauss_cache:
                gauss_cache[anc_name] = fit_gauss_trunk_params(x_anc)
            x_start = sample_trunk_gauss(
                x_anc,
                n_per_class,
                t_h,
                schedule,
                cached_params=gauss_cache[anc_name],
                seed=seed + u_idx,
            )
            t_start = t_h
        else:
            raise ValueError(f"Unknown trunk_type: {trunk_type}")

        cond = class_attrs[u_id].unsqueeze(0).expand(n_per_class, -1)
        x_gen, nfe = ddim_sample(
            eps_fn=eps_fn,
            schedule=schedule,
            x_start=x_start,
            t_start=t_start,
            num_steps=num_steps,
            eta=0.0,
            cond=cond,
            guidance_scale=guidance_scale,
            return_nfe=True,
        )
        xs.append(x_gen)
        ys.append(torch.full((n_per_class,), int(u_id), device=device, dtype=torch.long))
        nfes.append(nfe)
        if src is None:
            src = torch.full((n_per_class,), -1, device=device, dtype=torch.long)
        srcs.append(src.to(device=device, dtype=torch.long))
        uniq, cnt = torch.unique(src, return_counts=True)
        per_class.append({
            "class": int(u_id), "ancestor": anc_name, "split_node": split_node, "t_a": int(t_a),
            "t_h": int(t_h), "t_start": int(t_start), "nfe": int(nfe), "fallback_root": fallback_root,
            "source_counts": {int(k): int(v) for k, v in zip(uniq.tolist(), cnt.tolist()) if int(k) >= 0},
        })

    info = {"mean_nfe": float(sum(nfes) / max(len(nfes), 1)), "per_class": per_class,
            "src_y": torch.cat(srcs, dim=0)}
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0), info

