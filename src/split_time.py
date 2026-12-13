"""Split-time estimators: E-cls (probe classifier) and E-com (committor)."""

from typing import Callable, Dict, Optional, Tuple
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from src.diffusion import CosineSchedule, ddim_sample


def _fit_predict_logreg_torch(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    n_classes: int,
    C: float = 1.0,
    max_iter: int = 300,
) -> np.ndarray:
    """Multinomial L2 logistic regression with sklearn's objective (C * sum CE + 0.5 ||W||^2),
    fitted by full-batch L-BFGS on the features' device. Used for 2048-d real features where
    sklearn is too slow; the intercept is unpenalized as in sklearn."""
    n, d = x_tr.shape
    W = torch.zeros(d, n_classes, device=x_tr.device, dtype=torch.float32, requires_grad=True)
    b = torch.zeros(n_classes, device=x_tr.device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=max_iter, tolerance_grad=1e-6,
                            tolerance_change=1e-9, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = x_tr @ W + b
        loss = torch.nn.functional.cross_entropy(logits, y_tr, reduction="mean")
        loss = loss + 0.5 / (C * n) * (W * W).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return torch.argmax(x_te @ W + b, dim=1).cpu().numpy()


def estimate_split_e_cls(
    x_seen: torch.Tensor,
    child_labels: np.ndarray,
    schedule: CosineSchedule,
    n_grid: int = 30,
    delta: float = 0.05,
    n_splits: int = 5,
    seed: int = 0,
    max_iter: int = 300,
    backend: str = "sklearn",
    n_noise_draws: int = 1,
    null_z: Optional[float] = None,
) -> Tuple[int, Dict[str, np.ndarray]]:
    """Estimate split time t_a via 5-fold logistic regression on noised child features.

    backend='sklearn' (default, used for the toy) or 'torch' (same L2 objective, L-BFGS on GPU).

    Returns (t_a, curve_dict) where t_a is the smallest t on the log-SNR grid at
    which balanced accuracy stays <= threshold for all t' >= t.

    Default threshold: chance + delta (Phase 1 behaviour). Finite-sample guard for small nodes:
    - n_noise_draws > 1 averages the probe over independent forward-noise draws;
    - null_z (e.g. 1.645) sets threshold = chance + max(delta, null_z * SE0), where SE0 is the
      standard error of balanced accuracy for a chance-level predictor,
      SE0 = sqrt(sum_k p(1-p)/n_k) / K with p = 1/K and n_k the samples of child k.
      With ~75 samples and 2 children SE0 ~ 0.058, larger than delta = 0.05, so without
      this guard sampling noise alone keeps the probe "above chance" up to t = T.
    """
    unique_cls, counts = np.unique(child_labels, return_counts=True)
    n_children = len(unique_cls)
    if n_children < 2:
        raise ValueError("E-cls requires at least 2 seen children.")

    # Remap arbitrary child IDs to 0..n_children-1
    remap = {c: i for i, c in enumerate(unique_cls)}
    y = np.array([remap[c] for c in child_labels], dtype=np.int64)

    eff_splits = min(n_splits, int(counts.min()))
    if eff_splits < 2:
        raise ValueError("Need at least 2 samples in smallest child for CV.")

    ts = schedule.log_snr_grid(n_grid)
    chance = 1.0 / float(n_children)
    se0 = float(np.sqrt(np.sum(chance * (1.0 - chance) / counts)) / n_children)
    margin = float(delta) if null_z is None else max(float(delta), float(null_z) * se0)
    threshold = chance + margin

    bal_accs = np.zeros(len(ts), dtype=np.float64)
    torch_gen = torch.Generator(device=x_seen.device).manual_seed(seed)
    eps_draws = [
        torch.randn(x_seen.shape, generator=torch_gen, device=x_seen.device, dtype=x_seen.dtype)
        for _ in range(max(1, int(n_noise_draws)))
    ]
    skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=seed)

    y_t = torch.from_numpy(y).to(x_seen.device)

    def probe_acc(xt: torch.Tensor) -> float:
        xt_np = xt.detach().cpu().numpy()
        fold_accs = []
        for train_idx, val_idx in skf.split(xt_np, y):
            if backend == "torch":
                preds = _fit_predict_logreg_torch(
                    xt[train_idx], y_t[train_idx], xt[val_idx], n_children, max_iter=max_iter
                )
            else:
                clf = LogisticRegression(max_iter=max_iter, random_state=seed)
                clf.fit(xt_np[train_idx], y[train_idx])
                preds = clf.predict(xt_np[val_idx])
            fold_accs.append(balanced_accuracy_score(y[val_idx], preds))
        return float(np.mean(fold_accs))

    for idx, t_val in enumerate(ts):
        draw_accs = [
            probe_acc(schedule.q_sample(x_seen, int(t_val), noise=eps)[0]) for eps in eps_draws
        ]
        bal_accs[idx] = float(np.mean(draw_accs))

    # Smallest t such that bal_acc[j] <= threshold for all j >= i
    t_a = int(ts[-1])
    for i in range(len(ts)):
        if np.all(bal_accs[i:] <= threshold):
            t_a = int(ts[i])
            break

    log_snrs = np.array([schedule.log_snr(int(t)) for t in ts], dtype=np.float64)
    curve = {
        "t": ts,
        "log_snr": log_snrs,
        "bal_acc": bal_accs,
        "chance": np.full_like(bal_accs, chance),
        "threshold": np.full_like(bal_accs, threshold),
        "se0": se0,
        "margin": margin,
        "n_noise_draws": int(max(1, int(n_noise_draws))),
    }
    return t_a, curve


@torch.no_grad()
def estimate_split_e_com(
    x_seen: torch.Tensor,
    child_labels: np.ndarray,
    eps_uncond_fn: Callable[[torch.Tensor, torch.Tensor, Optional[torch.Tensor]], torch.Tensor],
    child_classifier_fn: Callable[[torch.Tensor], np.ndarray],
    schedule: CosineSchedule,
    n_grid: int = 20,
    k_restarts: int = 12,
    num_steps: int = 50,
    decided_thresh: int = 11,
    max_points: int = 60,
    seed: int = 0,
) -> Tuple[int, Dict[str, np.ndarray]]:
    """Estimate split time t_a via committor probability under unconditional reverse DDIM.

    A point x from child c is 'decided' at t if >= decided_thresh of k_restarts
    unconditional reverse trajectories from q(x_t | x) land back in child c.
    t_a is the median noise above which points become undecided.
    """
    unique_cls = np.unique(child_labels)
    if len(unique_cls) < 2:
        raise ValueError("E-com requires at least 2 seen children.")

    rng = np.random.default_rng(seed)
    # Balanced subsample up to max_points
    per_cls = max(1, max_points // len(unique_cls))
    sel_indices = []
    for c in unique_cls:
        c_idx = np.where(child_labels == c)[0]
        take = min(per_cls, len(c_idx))
        sel_indices.append(rng.choice(c_idx, size=take, replace=False))
    sel = np.concatenate(sel_indices)
    x_sub = x_seen[sel]
    y_sub = child_labels[sel]
    n_pts = len(sel)

    ts = schedule.log_snr_grid(n_grid)
    decided_matrix = np.zeros((n_pts, len(ts)), dtype=bool)
    torch_gen = torch.Generator(device=x_seen.device).manual_seed(seed)

    for j, t_val in enumerate(ts):
        # Expand each point k_restarts times: (n_pts * k_restarts, dim)
        x_rep = x_sub.repeat_interleave(k_restarts, dim=0)
        noise = torch.randn(x_rep.shape, generator=torch_gen, device=x_rep.device, dtype=x_rep.dtype)
        xt, _ = schedule.q_sample(x_rep, int(t_val), noise=noise)
        x0_rec = ddim_sample(
            eps_fn=eps_uncond_fn,
            schedule=schedule,
            x_start=xt,
            t_start=int(t_val),
            num_steps=num_steps,
            eta=0.0,
            cond=None,
            guidance_scale=0.0,
        )
        preds = child_classifier_fn(x0_rec).reshape(n_pts, k_restarts)
        matches = (preds == y_sub[:, None]).sum(axis=1)
        decided_matrix[:, j] = matches >= decided_thresh

    # For each point, find the first t above which it stays undecided (or first undecided t)
    flip_ts = np.zeros(n_pts, dtype=np.float64)
    for i in range(n_pts):
        row = decided_matrix[i]
        # Smallest t index j such that point stays undecided for all >= j
        t_flip = float(ts[-1])
        for j in range(len(ts)):
            if not np.any(row[j:]):
                t_flip = float(ts[j])
                break
        flip_ts[i] = t_flip

    t_a = int(round(float(np.median(flip_ts))))
    frac_decided = decided_matrix.mean(axis=0)
    log_snrs = np.array([schedule.log_snr(int(t)) for t in ts], dtype=np.float64)
    curve = {
        "t": ts,
        "log_snr": log_snrs,
        "frac_decided": frac_decided,
        "flip_ts": flip_ts,
    }
    return t_a, curve

