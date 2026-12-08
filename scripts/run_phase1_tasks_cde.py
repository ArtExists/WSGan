"""Tasks C, D, E: 10-seed log-SNR W2 curves with CIs, delta sensitivity, and fixed capture."""

import copy
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.diagnostics import (
    log_experiment_result,
    nearest_seen_sibling_by_mean,
    sibling_capture_rate,
)
from src.diffusion import CosineSchedule, ddim_sample
from src.gzsl import train_linear_classifier
from src.model import FeatureDenoiserMLP
from src.split_time import estimate_split_e_cls, estimate_split_e_com
from src.toy_gmm import HierarchicalGMM, wasserstein2_gaussian
from src.trunks import (
    fit_gauss_trunk_params,
    sample_trunk_gauss,
    sample_trunk_noise,
    sample_trunk_real,
)


def train_mlp_fast(
    gmm: HierarchicalGMM,
    x_seen: torch.Tensor,
    y_seen: torch.Tensor,
    schedule: CosineSchedule,
    epochs: int,
    hidden_dim: int,
    lr: float,
    batch_size: int,
    ema_decay: float,
    p_uncond: float,
    seed: int,
    device: torch.device,
) -> FeatureDenoiserMLP:
    torch.manual_seed(seed)
    attrs = torch.from_numpy(gmm.class_attrs).to(device)
    model = FeatureDenoiserMLP(
        feature_dim=gmm.dim,
        attr_dim=gmm.attr_dim,
        hidden_dim=hidden_dim,
        n_blocks=3,
        time_dim=64,
        attr_emb_dim=64,
    ).to(device)
    ema_model = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    n = x_seen.shape[0]
    gen = torch.Generator(device=device).manual_seed(seed)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            x0 = x_seen[idx]
            c = attrs[y_seen[idx]]
            t = torch.randint(1, schedule.T + 1, (x0.shape[0],), generator=gen, device=device)
            xt, eps = schedule.q_sample(x0, t)
            dm = torch.rand((x0.shape[0],), generator=gen, device=device) < p_uncond
            loss = F.mse_loss(model(xt, t, c, drop_mask=dm), eps)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                for pe, p in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(ema_decay).add_(p.data, alpha=1.0 - ema_decay)
    ema_model.eval()
    return ema_model


def eval_batched_w2_and_capture(
    gmm: HierarchicalGMM,
    x_seen: torch.Tensor,
    y_seen: torch.Tensor,
    schedule: CosineSchedule,
    t_grid: List[int],
    eps_fn_batched,
    num_steps: int,
    guidance_scale: float,
    seen_clf: torch.nn.Module,
    n_gen: int,
    seed: int,
    device: torch.device,
) -> Dict[str, object]:
    """Evaluate W2 and Task-E unified capture across `t_grid` in batched GPU passes."""
    true_cov = (gmm.sigma0 ** 2) * np.eye(gmm.dim)
    unseen_list = gmm.unseen_classes
    n_u = len(unseen_list)
    attrs = torch.from_numpy(gmm.class_attrs).to(device)

    # Nearest seen sibling by mean for each unseen class (within its family / overall seen)
    seen_means = {c: gmm.species_means[c] for c in gmm.seen_classes}
    nearest_sib = {u: nearest_seen_sibling_by_mean(gmm.species_means[u], seen_means) for u in unseen_list}

    # Pre-cache family trunks
    fam_cache = {}
    for f in range(gmm.n_families):
        fam_seen = [c for c in gmm.seen_classes if gmm.species_family[c] == f]
        mask = torch.isin(y_seen, torch.tensor(fam_seen, device=device))
        xa, ya = x_seen[mask], y_seen[mask]
        fam_cache[f] = (xa, ya, fit_gauss_trunk_params(xa))

    cond_all = torch.cat([attrs[u].unsqueeze(0).expand(n_gen, -1) for u in unseen_list], dim=0)
    nearest_all = torch.cat(
        [torch.full((n_gen,), nearest_sib[u], dtype=torch.long, device=device) for u in unseen_list], dim=0
    )

    def split_w2(x_gen: torch.Tensor) -> float:
        x_np = x_gen.cpu().numpy()
        w2s = []
        for idx_u, u in enumerate(unseen_list):
            sub = x_np[idx_u * n_gen : (idx_u + 1) * n_gen]
            w2s.append(
                wasserstein2_gaussian(sub.mean(0), np.cov(sub, rowvar=False), gmm.species_means[u], true_cov)
            )
        return float(np.mean(w2s))

    gen_t = torch.Generator(device=device).manual_seed(seed + 100)

    # T-noise baseline (evaluated at t=T)
    x_noise_start = sample_trunk_noise(n_u * n_gen, gmm.dim, device=device, generator=gen_t)
    x_noise_gen = ddim_sample(
        eps_fn=lambda x, t, cond=None: eps_fn_batched(x, t, cond, unseen_list, n_gen),
        schedule=schedule,
        x_start=x_noise_start,
        t_start=schedule.T,
        num_steps=num_steps,
        eta=0.0,
        cond=cond_all,
        guidance_scale=guidance_scale,
    )
    t_noise_w2 = split_w2(x_noise_gen)
    t_noise_cap = sibling_capture_rate(
        x_noise_gen, seen_clf, src_y=nearest_all, seen_classes=gmm.seen_classes
    )["exact_source_capture"]

    real_w2, real_cap = [], []
    gauss_w2, gauss_cap = [], []

    for t_h in t_grid:
        xr_starts, src_ys, xg_starts = [], [], []
        for idx_u, u in enumerate(unseen_list):
            f = int(gmm.species_family[u])
            xa, ya, gp = fam_cache[f]
            xr, sy = sample_trunk_real(xa, ya, n_gen, t_h, schedule, generator=gen_t)
            xr_starts.append(xr)
            src_ys.append(sy)
            xg = sample_trunk_gauss(xa, n_gen, t_h, schedule, cached_params=gp, seed=seed + 1000 * t_h + idx_u)
            xg_starts.append(xg)

        xr_cat = torch.cat(xr_starts, dim=0)
        sy_cat = torch.cat(src_ys, dim=0)
        xg_cat = torch.cat(xg_starts, dim=0)

        xr_gen = ddim_sample(
            eps_fn=lambda x, t, cond=None: eps_fn_batched(x, t, cond, unseen_list, n_gen),
            schedule=schedule,
            x_start=xr_cat,
            t_start=t_h,
            num_steps=num_steps,
            eta=0.0,
            cond=cond_all,
            guidance_scale=guidance_scale,
        )
        xg_gen = ddim_sample(
            eps_fn=lambda x, t, cond=None: eps_fn_batched(x, t, cond, unseen_list, n_gen),
            schedule=schedule,
            x_start=xg_cat,
            t_start=t_h,
            num_steps=num_steps,
            eta=0.0,
            cond=cond_all,
            guidance_scale=guidance_scale,
        )

        real_w2.append(split_w2(xr_gen))
        real_cap.append(
            sibling_capture_rate(xr_gen, seen_clf, src_y=sy_cat, seen_classes=gmm.seen_classes)["exact_source_capture"]
        )
        gauss_w2.append(split_w2(xg_gen))
        gauss_cap.append(
            sibling_capture_rate(xg_gen, seen_clf, src_y=nearest_all, seen_classes=gmm.seen_classes)["exact_source_capture"]
        )

    return {
        "T-noise": {"w2": t_noise_w2, "cap": t_noise_cap},
        "T-real": {"w2": real_w2, "cap": real_cap},
        "T-gauss": {"w2": gauss_w2, "cap": gauss_cap},
    }


def bootstrap_argmin_and_offsets(
    curves: np.ndarray,
    log_snrs: np.ndarray,
    t_grid: np.ndarray,
    est_log_snrs: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Bootstrap over seeds to get 95% CI of curve argmin and estimator offsets in log-SNR."""
    rng = np.random.default_rng(seed)
    n_seeds = curves.shape[0]
    mean_curve = curves.mean(axis=0)
    se_curve = curves.std(axis=0, ddof=1) / np.sqrt(n_seeds)

    idx_star = int(np.argmin(mean_curve))
    lam_star = float(log_snrs[idx_star])
    t_star = int(t_grid[idx_star])

    # 1-SE region around minimum
    thresh_1se = float(mean_curve[idx_star] + se_curve[idx_star])
    in_1se = np.where(mean_curve <= thresh_1se)[0]
    lam_1se_hi = float(log_snrs[in_1se[0]])
    lam_1se_lo = float(log_snrs[in_1se[-1]])
    width_1se_lam = lam_1se_hi - lam_1se_lo
    width_1se_t = int(t_grid[in_1se[-1]] - t_grid[in_1se[0]])

    # Bootstrap replicates of population mean curve argmin and estimator offsets
    boot_lams = np.empty(n_boot, dtype=np.float64)
    boot_ts = np.empty(n_boot, dtype=np.float64)
    boot_offsets = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_idx = rng.integers(0, n_seeds, size=n_seeds)
        b_mean = curves[s_idx].mean(axis=0)
        j = int(np.argmin(b_mean))
        boot_lams[b] = log_snrs[j]
        boot_ts[b] = t_grid[j]
        boot_offsets[b] = float(np.mean(est_log_snrs[s_idx])) - log_snrs[j]

    # Also per-seed argmin stats
    seed_argmins = np.argmin(curves, axis=1)
    seed_lams = log_snrs[seed_argmins]

    return {
        "argmin_lam": lam_star,
        "argmin_t": t_star,
        "argmin_lam_ci95": (float(np.quantile(boot_lams, 0.025)), float(np.quantile(boot_lams, 0.975))),
        "argmin_t_ci95": (float(np.quantile(boot_ts, 0.025)), float(np.quantile(boot_ts, 0.975))),
        "per_seed_lam_mean": float(np.mean(seed_lams)),
        "per_seed_lam_std": float(np.std(seed_lams, ddof=1)),
        "offset_lam_mean": float(np.mean(est_log_snrs) - lam_star),
        "offset_lam_ci95": (float(np.quantile(boot_offsets, 0.025)), float(np.quantile(boot_offsets, 0.975))),
        "one_se_lam_range": (lam_1se_lo, lam_1se_hi),
        "one_se_width_lam": width_1se_lam,
        "one_se_width_t": width_1se_t,
    }


def main() -> None:
    with open(ROOT / "configs" / "toy_gmm.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tcfg = cfg["toy"]
    dcfg = cfg["diffusion"]
    schedule = CosineSchedule(T=dcfg["T"]).to(device)

    # 16 points evenly spaced in log-SNR from +3.0 (t~130) to -7.0 (t~981)
    lam_grid = np.linspace(3.0, -7.0, 16)
    t_grid_arr = np.array([schedule.t_from_log_snr(float(l)) for l in lam_grid], dtype=np.int64)
    # Deduplicate if needed while preserving order
    t_grid = []
    for tv in t_grid_arr:
        if not t_grid or tv > t_grid[-1]:
            t_grid.append(int(tv))
    t_grid_arr = np.array(t_grid, dtype=np.int64)
    log_snrs = np.array([schedule.log_snr(t) for t in t_grid], dtype=np.float64)

    seeds = list(range(10))
    # Use converged 1600-epoch w=256 budget from Task B
    epochs = 1600
    hidden_dim = 256

    print(f"Running Tasks C, D, E on {device} across {len(seeds)} seeds, {len(t_grid)} log-SNR levels...")

    # --- Task D: Delta sensitivity (seed 0..2 average for E-cls, analytic exact, E-com) ---
    deltas = [0.02, 0.05, 0.10, 0.15]
    delta_table = []
    gmm0 = HierarchicalGMM(
        tcfg["n_families"], tcfg["n_species_per_family"], tcfg["dim"],
        tcfg["delta1"], tcfg["delta2"], tcfg["sigma0"], seed=0
    )
    x_seen0, y_seen0 = gmm0.sample_dataset(gmm0.seen_classes, tcfg["n_train_per_class"], seed=0)
    fam0_seen = [c for c in gmm0.seen_classes if gmm0.species_family[c] == 0]
    fam0_mask0 = torch.isin(y_seen0, torch.tensor(fam0_seen))

    for d_val in deltas:
        an_d = gmm0.analytic_split_times(schedule, n_grid=50, n_mc=8000, delta=d_val, seed=0)
        t_an = int(an_d["t_species"])
        t_ecls_list = []
        for s in [0, 1, 2]:
            gmms = HierarchicalGMM(
                tcfg["n_families"], tcfg["n_species_per_family"], tcfg["dim"],
                tcfg["delta1"], tcfg["delta2"], tcfg["sigma0"], seed=s
            )
            xs, ys = gmms.sample_dataset(gmms.seen_classes, tcfg["n_train_per_class"], seed=s)
            f0s = [c for c in gmms.seen_classes if gmms.species_family[c] == 0]
            f0m = torch.isin(ys, torch.tensor(f0s))
            te, _ = estimate_split_e_cls(xs[f0m], ys[f0m].numpy(), schedule, n_grid=50, delta=d_val, seed=s)
            t_ecls_list.append(te)
        t_ec_mean = int(round(float(np.mean(t_ecls_list))))
        delta_table.append({
            "delta": d_val,
            "analytic_t": t_an,
            "analytic_lam": schedule.log_snr(t_an),
            "ecls_t_mean": float(np.mean(t_ecls_list)),
            "ecls_t_std": float(np.std(t_ecls_list)),
            "ecls_lam": float(np.mean([schedule.log_snr(t) for t in t_ecls_list])),
        })

    # --- Tasks C & E: 10 seeds ---
    oracle_real_w2, oracle_gauss_w2, oracle_noise_w2 = [], [], []
    oracle_real_cap, oracle_gauss_cap, oracle_noise_cap = [], [], []
    mlp_real_w2, mlp_gauss_w2, mlp_noise_w2 = [], [], []
    mlp_real_cap, mlp_gauss_cap, mlp_noise_cap = [], [], []

    t_analytic_list, t_ecls_list, t_ecom_oracle_list, t_ecom_mlp_list = [], [], [], []

    for s in seeds:
        gmm = HierarchicalGMM(
            tcfg["n_families"], tcfg["n_species_per_family"], tcfg["dim"],
            tcfg["delta1"], tcfg["delta2"], tcfg["sigma0"], seed=s
        )
        x_seen, y_seen = gmm.sample_dataset(gmm.seen_classes, tcfg["n_train_per_class"], seed=s)
        x_seen, y_seen = x_seen.to(device), y_seen.to(device)
        seen_clf = train_linear_classifier(
            x_seen, y_seen, num_classes=gmm.n_classes, epochs=120, lr=1e-2, seed=s, device=device
        )

        f0s = [c for c in gmm.seen_classes if gmm.species_family[c] == 0]
        f0m = torch.isin(y_seen, torch.tensor(f0s, device=device))

        def child_clf_fn(x_rec: torch.Tensor, f0s=f0s, clf=seen_clf) -> np.ndarray:
            with torch.no_grad():
                sub = clf(x_rec.to(device))[:, f0s]
                idx = torch.argmax(sub, dim=-1).cpu().numpy()
                return np.array([f0s[i] for i in idx])

        an = gmm.analytic_split_times(schedule, n_grid=50, n_mc=8000, delta=0.05, seed=s)
        t_an = int(an["t_species"])
        t_ecls, _ = estimate_split_e_cls(x_seen[f0m], y_seen[f0m].cpu().numpy(), schedule, n_grid=50, delta=0.05, seed=s)
        t_ecom_or, _ = estimate_split_e_com(
            x_seen[f0m], y_seen[f0m].cpu().numpy(),
            lambda x, t, cond=None, g=gmm: g.exact_eps_uncond_seen(x, t, schedule),
            child_clf_fn, schedule, n_grid=25, k_restarts=32, num_steps=dcfg["num_steps"],
            decided_thresh=29, max_points=40, seed=s
        )

        # Batched oracle eps_fn
        def oracle_eps_batched(x, t, cond, unseen_list, n_gen, g=gmm):
            if cond is None:
                return g.exact_eps_uncond_seen(x, t, schedule)
            outs = []
            for i_u, u_id in enumerate(unseen_list):
                s0, s1 = i_u * n_gen, (i_u + 1) * n_gen
                outs.append(g.exact_eps_conditional(x[s0:s1], t[s0:s1], schedule, u_id))
            return torch.cat(outs, dim=0)

        or_res = eval_batched_w2_and_capture(
            gmm, x_seen, y_seen, schedule, t_grid, oracle_eps_batched,
            dcfg["num_steps"], dcfg["guidance_scale_oracle"], seen_clf,
            tcfg["n_eval_per_class"], s, device
        )

        # Converged MLP (1600ep, w=256)
        mlp = train_mlp_fast(
            gmm, x_seen, y_seen, schedule, epochs=epochs, hidden_dim=hidden_dim,
            lr=cfg["model"]["lr"], batch_size=cfg["model"]["batch_size"],
            ema_decay=cfg["model"]["ema_decay"], p_uncond=cfg["model"]["p_uncond"],
            seed=s, device=device,
        )

        t_ecom_m, _ = estimate_split_e_com(
            x_seen[f0m], y_seen[f0m].cpu().numpy(),
            lambda x, t, cond=None, m=mlp: m(x, t, None),
            child_clf_fn, schedule, n_grid=25, k_restarts=32, num_steps=dcfg["num_steps"],
            decided_thresh=29, max_points=40, seed=s
        )

        def mlp_eps_batched(x, t, cond, unseen_list, n_gen, m=mlp):
            return m(x, t, cond)

        m_res = eval_batched_w2_and_capture(
            gmm, x_seen, y_seen, schedule, t_grid, mlp_eps_batched,
            dcfg["num_steps"], dcfg["guidance_scale_mlp"], seen_clf,
            tcfg["n_eval_per_class"], s, device
        )

        t_analytic_list.append(t_an)
        t_ecls_list.append(t_ecls)
        t_ecom_oracle_list.append(t_ecom_or)
        t_ecom_mlp_list.append(t_ecom_m)

        oracle_real_w2.append(or_res["T-real"]["w2"])
        oracle_gauss_w2.append(or_res["T-gauss"]["w2"])
        oracle_noise_w2.append(or_res["T-noise"]["w2"])
        oracle_real_cap.append(or_res["T-real"]["cap"])
        oracle_gauss_cap.append(or_res["T-gauss"]["cap"])
        oracle_noise_cap.append(or_res["T-noise"]["cap"])

        mlp_real_w2.append(m_res["T-real"]["w2"])
        mlp_gauss_w2.append(m_res["T-gauss"]["w2"])
        mlp_noise_w2.append(m_res["T-noise"]["w2"])
        mlp_real_cap.append(m_res["T-real"]["cap"])
        mlp_gauss_cap.append(m_res["T-gauss"]["cap"])
        mlp_noise_cap.append(m_res["T-noise"]["cap"])

        log_experiment_result(
            str(ROOT / "results" / "results.csv"),
            "phase1_task_cde_10seed",
            {**cfg, "epochs": epochs, "hidden_dim": hidden_dim, "n_seeds": 10, "e_com_k": 32, "e_com_thresh": "29/32"},
            "toy_gmm",
            s,
            {
                "t_analytic": t_an,
                "t_ecls": t_ecls,
                "t_ecom_oracle": t_ecom_or,
                "t_ecom_mlp": t_ecom_m,
                "oracle_noise_w2": or_res["T-noise"]["w2"],
                "oracle_real_min_w2": min(or_res["T-real"]["w2"]),
                "mlp_noise_w2": m_res["T-noise"]["w2"],
                "mlp_real_min_w2": min(m_res["T-real"]["w2"]),
                "mlp_real_argmin_t": t_grid[int(np.argmin(m_res["T-real"]["w2"]))],
                "mlp_gauss_min_w2": min(m_res["T-gauss"]["w2"]),
                "mlp_gauss_argmin_t": t_grid[int(np.argmin(m_res["T-gauss"]["w2"]))],
                "mlp_noise_cap": m_res["T-noise"]["cap"],
            },
        )
        print(f"  seed {s}: mlp T-noise={m_res['T-noise']['w2']:.3f}, best real={min(m_res['T-real']['w2']):.3f} (t={t_grid[int(np.argmin(m_res['T-real']['w2']))]}), E-cls={t_ecls}, E-com={t_ecom_m}")

    # Convert to arrays (10, n_grid)
    mlp_real_arr = np.array(mlp_real_w2)
    mlp_gauss_arr = np.array(mlp_gauss_w2)
    or_real_arr = np.array(oracle_real_w2)
    or_gauss_arr = np.array(oracle_gauss_w2)

    lam_an = np.array([schedule.log_snr(t) for t in t_analytic_list])
    lam_ecls = np.array([schedule.log_snr(t) for t in t_ecls_list])
    lam_ecom_m = np.array([schedule.log_snr(t) for t in t_ecom_mlp_list])
    lam_ecom_or = np.array([schedule.log_snr(t) for t in t_ecom_oracle_list])

    print("\n=== Task D: Delta Sensitivity Table ===")
    for row in delta_table:
        print(
            f"  delta={row['delta']:.2f}: analytic t={row['analytic_t']} (logSNR={row['analytic_lam']:.2f}) | "
            f"E-cls t={row['ecls_t_mean']:.1f}+/-{row['ecls_t_std']:.1f} (logSNR={row['ecls_lam']:.2f})"
        )
    print(f"  E-com (k=32, 29/32) [delta-independent]: Oracle t={np.mean(t_ecom_oracle_list):.1f} (logSNR={np.mean(lam_ecom_or):.2f}), MLP t={np.mean(t_ecom_mlp_list):.1f} (logSNR={np.mean(lam_ecom_m):.2f})")

    print("\n=== Task C: Argmin, Offset CIs, and 1-SE Width (10 seeds, converged 1600ep w=256) ===")
    for trunk_name, arr in [("T-real", mlp_real_arr), ("T-gauss", mlp_gauss_arr)]:
        for est_name, est_lams in [("Analytic", lam_an), ("E-cls", lam_ecls), ("E-com(MLP)", lam_ecom_m)]:
            st = bootstrap_argmin_and_offsets(arr, log_snrs, t_grid_arr, est_lams, seed=0)
            if est_name == "Analytic":
                print(
                    f"  {trunk_name} argmin: t={st['argmin_t']} (logSNR={st['argmin_lam']:.2f}, "
                    f"boot 95% CI [{st['argmin_lam_ci95'][0]:.2f}, {st['argmin_lam_ci95'][1]:.2f}]); "
                    f"per-seed logSNR={st['per_seed_lam_mean']:.2f}+/-{st['per_seed_lam_std']:.2f}; "
                    f"1-SE region [{st['one_se_lam_range'][0]:.2f}, {st['one_se_lam_range'][1]:.2f}] "
                    f"(width={st['one_se_width_lam']:.2f} logSNR / {st['one_se_width_t']} steps)"
                )
            print(
                f"    offset ({est_name} - argmin): {st['offset_lam_mean']:+.2f} "
                f"(95% CI [{st['offset_lam_ci95'][0]:+.2f}, {st['offset_lam_ci95'][1]:+.2f}])"
            )

    # Save Task C & E Figure (log-SNR x-axis, 10 seeds)
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    def mean_se(a):
        return a.mean(axis=0), a.std(axis=0, ddof=1) / np.sqrt(a.shape[0])

    or_r_m, or_r_se = mean_se(or_real_arr)
    or_g_m, or_g_se = mean_se(or_gauss_arr)
    or_n_m = float(np.mean(oracle_noise_w2))

    m_r_m, m_r_se = mean_se(mlp_real_arr)
    m_g_m, m_g_se = mean_se(mlp_gauss_arr)
    m_n_m = float(np.mean(mlp_noise_w2))

    cap_r_m, cap_r_se = mean_se(np.array(mlp_real_cap))
    cap_g_m, cap_g_se = mean_se(np.array(mlp_gauss_cap))
    cap_n_m = float(np.mean(mlp_noise_cap))

    lam_an_m = float(np.mean(lam_an))
    lam_ecls_m = float(np.mean(lam_ecls))
    lam_ecom_or_m = float(np.mean(lam_ecom_or))
    lam_ecom_m_m = float(np.mean(lam_ecom_m))

    # Panel 1: Oracle on log-SNR axis (descending log-SNR = increasing noise left to right)
    ax = axes[0]
    ax.errorbar(log_snrs, or_r_m, yerr=or_r_se, fmt="o-", capsize=3, label="T-real")
    ax.errorbar(log_snrs, or_g_m, yerr=or_g_se, fmt="s-", capsize=3, label="T-gauss")
    ax.axhline(or_n_m, color="k", linestyle="--", label=f"T-noise ({or_n_m:.3f})")
    ax.axvline(lam_an_m, color="tab:red", linestyle=":", label=f"Analytic ({lam_an_m:.2f})")
    ax.axvline(lam_ecls_m, color="tab:green", linestyle="-.", label=f"E-cls ({lam_ecls_m:.2f})")
    ax.axvline(lam_ecom_or_m, color="tab:purple", linestyle="--", label=f"E-com k=32 ({lam_ecom_or_m:.2f})")
    ax.invert_xaxis()
    ax.set_xlabel("Handover log-SNR (low noise -> high noise)")
    ax.set_ylabel("$W_2$ to true unseen Gaussian")
    ax.set_title("Exact Score Oracle (10 seeds, mean +/- SE)")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.3)

    # Panel 2: Learned MLP on log-SNR axis
    ax = axes[1]
    ax.errorbar(log_snrs, m_r_m, yerr=m_r_se, fmt="o-", capsize=3, label="T-real")
    ax.errorbar(log_snrs, m_g_m, yerr=m_g_se, fmt="s-", capsize=3, label="T-gauss")
    ax.axhline(m_n_m, color="k", linestyle="--", label=f"T-noise ({m_n_m:.3f})")
    ax.axvline(lam_an_m, color="tab:red", linestyle=":", label=f"Analytic ({lam_an_m:.2f})")
    ax.axvline(lam_ecls_m, color="tab:green", linestyle="-.", label=f"E-cls ({lam_ecls_m:.2f})")
    ax.axvline(lam_ecom_m_m, color="tab:purple", linestyle="--", label=f"E-com k=32 ({lam_ecom_m_m:.2f})")
    ax.invert_xaxis()
    ax.set_xlabel("Handover log-SNR (low noise -> high noise)")
    ax.set_ylabel("$W_2$ to true unseen Gaussian")
    ax.set_title("Converged MLP (1600ep, w=256, 10 seeds, mean +/- SE)")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.3)

    # Panel 3: Task E fixed capture diagnostic on generated outputs (t=0)
    ax = axes[2]
    ax.errorbar(log_snrs, cap_r_m, yerr=cap_r_se, fmt="o-", capsize=3, label="T-real (vs source sibling)")
    ax.errorbar(log_snrs, cap_g_m, yerr=cap_g_se, fmt="s-", capsize=3, label="T-gauss (vs nearest sibling)")
    ax.axhline(cap_n_m, color="k", linestyle="--", label=f"T-noise chance ({cap_n_m:.3f})")
    ax.axvline(lam_an_m, color="tab:red", linestyle=":")
    ax.axvline(lam_ecls_m, color="tab:green", linestyle="-.")
    ax.axvline(lam_ecom_m_m, color="tab:purple", linestyle="--")
    ax.invert_xaxis()
    ax.set_xlabel("Handover log-SNR (low noise -> high noise)")
    ax.set_ylabel("Sibling capture rate (at $t=0$)")
    ax.set_title("Unified Capture on Generated Outputs (10 seeds)")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.3)

    fig.suptitle(
        "Phase 1 Gate (Isotropic Toy GMM, 10 seeds [0..9], mean +/- SE; E-com at k=32, 29/32)",
        fontsize=11,
    )
    fig.tight_layout()
    out_path = fig_dir / "phase1_toy_gate_v2.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()

