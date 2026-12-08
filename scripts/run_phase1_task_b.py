"""Task B: Denoiser training budget check (current, 4x steps, 4x steps + 2x width)."""

import copy
import sys
from pathlib import Path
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

from src.diagnostics import log_experiment_result
from src.diffusion import CosineSchedule, ddim_sample
from src.model import FeatureDenoiserMLP
from src.toy_gmm import HierarchicalGMM, wasserstein2_gaussian
from src.trunks import (
    fit_gauss_trunk_params,
    sample_trunk_gauss,
    sample_trunk_noise,
    sample_trunk_real,
)


def train_and_eval_budget(
    gmm: HierarchicalGMM,
    schedule: CosineSchedule,
    epochs: int,
    hidden_dim: int,
    cfg: dict,
    t_grid: list,
    seed: int,
    device: torch.device,
) -> dict:
    tcfg = cfg["toy"]
    mcfg = cfg["model"]
    dcfg = cfg["diffusion"]

    x_seen, y_seen = gmm.sample_dataset(gmm.seen_classes, tcfg["n_train_per_class"], seed=seed)
    x_seen_val, y_seen_val = gmm.sample_dataset(gmm.seen_classes, tcfg["n_eval_per_class"], seed=seed + 10)
    x_seen, y_seen = x_seen.to(device), y_seen.to(device)
    x_seen_val, y_seen_val = x_seen_val.to(device), y_seen_val.to(device)
    attrs = torch.from_numpy(gmm.class_attrs).to(device)

    torch.manual_seed(seed)
    model = FeatureDenoiserMLP(
        feature_dim=gmm.dim,
        attr_dim=gmm.attr_dim,
        hidden_dim=hidden_dim,
        n_blocks=mcfg["n_blocks"],
        time_dim=mcfg["time_dim"],
        attr_emb_dim=mcfg["attr_emb_dim"],
    ).to(device)
    ema_model = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=mcfg["lr"], weight_decay=1e-4)

    n = x_seen.shape[0]
    bsz = mcfg["batch_size"]
    gen = torch.Generator(device=device).manual_seed(seed)
    ema = mcfg["ema_decay"]
    steps = 0

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen, device=device)
        for i in range(0, n, bsz):
            idx = perm[i : i + bsz]
            x0 = x_seen[idx]
            c = attrs[y_seen[idx]]
            t = torch.randint(1, schedule.T + 1, (x0.shape[0],), generator=gen, device=device)
            xt, eps = schedule.q_sample(x0, t)
            dm = torch.rand((x0.shape[0],), generator=gen, device=device) < mcfg["p_uncond"]
            loss = F.mse_loss(model(xt, t, c, drop_mask=dm), eps)
            opt.zero_grad()
            loss.backward()
            opt.step()
            steps += 1
            with torch.no_grad():
                for pe, p in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(ema).add_(p.data, alpha=1.0 - ema)

    ema_model.eval()

    # Validation denoising loss on held-out SEEN species (fixed noise draws across budgets)
    val_gen = torch.Generator(device=device).manual_seed(seed + 999)
    val_losses = []
    with torch.no_grad():
        for _ in range(5):
            t_v = torch.randint(1, schedule.T + 1, (x_seen_val.shape[0],), generator=val_gen, device=device)
            eps_v = torch.randn(x_seen_val.shape, generator=val_gen, device=device, dtype=x_seen_val.dtype)
            xt_v, _ = schedule.q_sample(x_seen_val, t_v, noise=eps_v)
            pred_v = ema_model(xt_v, t_v, attrs[y_seen_val])
            val_losses.append(float(F.mse_loss(pred_v, eps_v).item()))
    val_loss = float(np.mean(val_losses))

    eps_fn = lambda x, t, cond=None: ema_model(x, t, cond)
    true_cov = (gmm.sigma0 ** 2) * np.eye(gmm.dim)
    n_gen = tcfg["n_eval_per_class"]
    w = dcfg["guidance_scale_mlp"]

    # T-noise
    gen_t = torch.Generator(device=device).manual_seed(seed + 100)
    w2_noise = []
    for u in gmm.unseen_classes:
        xs = sample_trunk_noise(n_gen, gmm.dim, device=device, generator=gen_t)
        xg = ddim_sample(
            eps_fn, schedule, xs, schedule.T, num_steps=dcfg["num_steps"],
            cond=attrs[u].unsqueeze(0).expand(n_gen, -1), guidance_scale=w,
        ).cpu().numpy()
        w2_noise.append(wasserstein2_gaussian(xg.mean(0), np.cov(xg, rowvar=False), gmm.species_means[u], true_cov))

    # T-real and T-gauss across t_grid
    fam_cache = {}
    for f in range(gmm.n_families):
        fam_seen = [c for c in gmm.seen_classes if gmm.species_family[c] == f]
        mask = torch.isin(y_seen, torch.tensor(fam_seen, device=device))
        xa, ya = x_seen[mask], y_seen[mask]
        fam_cache[f] = (xa, ya, fit_gauss_trunk_params(xa))

    w2_real_curve, w2_gauss_curve = [], []
    for t_h in t_grid:
        wr, wg = [], []
        for idx_u, u in enumerate(gmm.unseen_classes):
            f = int(gmm.species_family[u])
            xa, ya, gp = fam_cache[f]
            cond = attrs[u].unsqueeze(0).expand(n_gen, -1)

            xr, _ = sample_trunk_real(xa, ya, n_gen, t_h, schedule, generator=gen_t)
            xgr = ddim_sample(
                eps_fn, schedule, xr, t_h, num_steps=dcfg["num_steps"], cond=cond, guidance_scale=w
            ).cpu().numpy()
            wr.append(wasserstein2_gaussian(xgr.mean(0), np.cov(xgr, rowvar=False), gmm.species_means[u], true_cov))

            xgs = sample_trunk_gauss(xa, n_gen, t_h, schedule, cached_params=gp, seed=seed + 1000 * t_h + idx_u)
            xgg = ddim_sample(
                eps_fn, schedule, xgs, t_h, num_steps=dcfg["num_steps"], cond=cond, guidance_scale=w
            ).cpu().numpy()
            wg.append(wasserstein2_gaussian(xgg.mean(0), np.cov(xgg, rowvar=False), gmm.species_means[u], true_cov))

        w2_real_curve.append(float(np.mean(wr)))
        w2_gauss_curve.append(float(np.mean(wg)))

    best_real = float(min(w2_real_curve))
    best_gauss = float(min(w2_gauss_curve))
    t_noise = float(np.mean(w2_noise))
    return {
        "steps": steps,
        "val_loss": val_loss,
        "T_noise_w2": t_noise,
        "best_T_real_w2": best_real,
        "best_T_real_t": int(t_grid[int(np.argmin(w2_real_curve))]),
        "best_T_gauss_w2": best_gauss,
        "best_T_gauss_t": int(t_grid[int(np.argmin(w2_gauss_curve))]),
        "gap_real": t_noise - best_real,
        "gap_gauss": t_noise - best_gauss,
    }


def main() -> None:
    with open(ROOT / "configs" / "toy_gmm.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tcfg = cfg["toy"]
    dcfg = cfg["diffusion"]
    schedule = CosineSchedule(T=dcfg["T"]).to(device)
    t_grid = [int(t) for t in cfg["t_h_grid"]]
    seeds = [int(s) for s in cfg["seeds"]]

    budgets = [
        ("current (400ep, w=256)", cfg["model"]["epochs"], cfg["model"]["hidden_dim"]),
        ("4x_steps (1600ep, w=256)", cfg["model"]["epochs"] * 4, cfg["model"]["hidden_dim"]),
        ("4x_steps_2x_width (1600ep, w=512)", cfg["model"]["epochs"] * 4, cfg["model"]["hidden_dim"] * 2),
    ]

    summary_rows = []
    for name, epochs, width in budgets:
        seed_res = []
        for s in seeds:
            gmm = HierarchicalGMM(
                tcfg["n_families"], tcfg["n_species_per_family"], tcfg["dim"],
                tcfg["delta1"], tcfg["delta2"], tcfg["sigma0"], seed=s
            )
            res = train_and_eval_budget(gmm, schedule, epochs, width, cfg, t_grid, s, device)
            seed_res.append(res)
            log_experiment_result(
                str(ROOT / "results" / "results.csv"),
                f"phase1_task_b_{name.split()[0]}",
                {**cfg, "budget": name, "epochs": epochs, "hidden_dim": width},
                "toy_gmm",
                s,
                res,
            )

        agg = {"name": name, "steps": seed_res[0]["steps"]}
        for k in ["val_loss", "T_noise_w2", "best_T_real_w2", "best_T_gauss_w2", "gap_real", "gap_gauss"]:
            vals = [r[k] for r in seed_res]
            agg[f"{k}_mean"] = float(np.mean(vals))
            agg[f"{k}_std"] = float(np.std(vals))
        summary_rows.append(agg)
        print(
            f"{name}: steps={agg['steps']}, val_loss={agg['val_loss_mean']:.4f}+/-{agg['val_loss_std']:.4f}, "
            f"T-noise={agg['T_noise_w2_mean']:.4f}+/-{agg['T_noise_w2_std']:.4f}, "
            f"best T-real={agg['best_T_real_w2_mean']:.4f}+/-{agg['best_T_real_w2_std']:.4f}, "
            f"best T-gauss={agg['best_T_gauss_w2_mean']:.4f}+/-{agg['best_T_gauss_w2_std']:.4f}, "
            f"gap(real)={agg['gap_real_mean']:.4f}"
        )

    # Plot gap vs training budget
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x_pos = np.arange(len(summary_rows))
    labels = ["1x\n(400ep, w=256)", "4x steps\n(1600ep, w=256)", "4x steps + 2x width\n(1600ep, w=512)"]

    ax = axes[0]
    ax.errorbar(x_pos, [r["T_noise_w2_mean"] for r in summary_rows], yerr=[r["T_noise_w2_std"] for r in summary_rows], fmt="k--o", capsize=4, label="T-noise W2")
    ax.errorbar(x_pos, [r["best_T_real_w2_mean"] for r in summary_rows], yerr=[r["best_T_real_w2_std"] for r in summary_rows], fmt="o-", capsize=4, label="Best T-real W2")
    ax.errorbar(x_pos, [r["best_T_gauss_w2_mean"] for r in summary_rows], yerr=[r["best_T_gauss_w2_std"] for r in summary_rows], fmt="s-", capsize=4, label="Best T-gauss W2")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("$W_2$ to true unseen Gaussian")
    ax.set_title(f"Task B: W2 vs Training Budget ({len(seeds)} seeds)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.errorbar(x_pos, [r["gap_real_mean"] for r in summary_rows], yerr=[r["gap_real_std"] for r in summary_rows], fmt="o-", capsize=4, label="T-noise minus best T-real")
    ax.errorbar(x_pos, [r["gap_gauss_mean"] for r in summary_rows], yerr=[r["gap_gauss_std"] for r in summary_rows], fmt="s-", capsize=4, label="T-noise minus best T-gauss")
    ax.axhline(0.0, color="k", linestyle=":")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Warm-start gain $\\Delta W_2$")
    ax.set_title(f"Task B: Warm-Start Gain vs Budget ({len(seeds)} seeds)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out_path = fig_dir / "phase1_task_b_budget.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()

