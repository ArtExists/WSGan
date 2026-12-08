"""Task F: Non-Gaussian toy variants (anisotropic covariance and Student-t df=5) to test H4."""

import sys
from pathlib import Path
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_phase1_tasks_cde import train_mlp_fast
from src.diagnostics import (
    log_experiment_result,
    nearest_seen_sibling_by_mean,
    sibling_capture_rate,
)
from src.diffusion import CosineSchedule, ddim_sample
from src.gzsl import train_linear_classifier
from src.split_time import estimate_split_e_cls
from src.toy_gmm import (
    HierarchicalGMM,
    empirical_wasserstein2,
    wasserstein2_gaussian,
)
from src.trunks import (
    fit_gauss_trunk_params,
    sample_trunk_gauss,
    sample_trunk_noise,
    sample_trunk_real,
)


def run_variant(
    variant: str,
    cfg: dict,
    schedule: CosineSchedule,
    t_grid: List[int],
    log_snrs: np.ndarray,
    seeds: List[int],
    device: torch.device,
) -> dict:
    assert variant in ("anisotropic", "student_t")
    print(f"\n=== Task F Variant: {variant} (learned denoiser ONLY; no closed-form exact score) ===")

    tcfg = cfg["toy"]
    dcfg = cfg["diffusion"]
    epochs = 1600
    hidden_dim = 256
    n_gen = tcfg["n_eval_per_class"]

    real_w2_seeds, gauss_w2_seeds, noise_w2_seeds = [], [], []
    real_cap_seeds, gauss_cap_seeds, noise_cap_seeds = [], [], []
    ecls_lams = []

    for s in seeds:
        gmm = HierarchicalGMM(
            n_families=tcfg["n_families"],
            n_species_per_family=tcfg["n_species_per_family"],
            dim=tcfg["dim"],
            delta1=tcfg["delta1"],
            delta2=tcfg["delta2"],
            sigma0=tcfg["sigma0"],
            variant=variant,
            n_high_var=5,
            sigma_hi=0.70,
            sigma_lo=0.12,
            student_df=5.0,
            seed=s,
        )
        # Confirm exact score raises for non-isotropic
        try:
            gmm.exact_eps_uncond_seen(torch.zeros(1, gmm.dim), torch.tensor([100]), schedule)
            raise RuntimeError("Expected ValueError for non-isotropic exact score")
        except ValueError:
            pass

        x_seen, y_seen = gmm.sample_dataset(gmm.seen_classes, tcfg["n_train_per_class"], seed=s)
        x_seen, y_seen = x_seen.to(device), y_seen.to(device)
        seen_clf = train_linear_classifier(
            x_seen, y_seen, num_classes=gmm.n_classes, epochs=120, lr=1e-2, seed=s, device=device
        )

        f0s = [c for c in gmm.seen_classes if gmm.species_family[c] == 0]
        f0m = torch.isin(y_seen, torch.tensor(f0s, device=device))
        t_ecls, _ = estimate_split_e_cls(
            x_seen[f0m], y_seen[f0m].cpu().numpy(), schedule, n_grid=30, delta=0.05, seed=s
        )
        ecls_lams.append(schedule.log_snr(t_ecls))

        mlp = train_mlp_fast(
            gmm, x_seen, y_seen, schedule, epochs=epochs, hidden_dim=hidden_dim,
            lr=cfg["model"]["lr"], batch_size=cfg["model"]["batch_size"],
            ema_decay=cfg["model"]["ema_decay"], p_uncond=cfg["model"]["p_uncond"],
            seed=s, device=device,
        )

        unseen_list = gmm.unseen_classes
        n_u = len(unseen_list)
        attrs = torch.from_numpy(gmm.class_attrs).to(device)
        seen_means = {c: gmm.species_means[c] for c in gmm.seen_classes}
        nearest_sib = {u: nearest_seen_sibling_by_mean(gmm.species_means[u], seen_means) for u in unseen_list}

        # Held-out true unseen samples for empirical W2 (used for student_t)
        x_unseen_true_map = {}
        for u in unseen_list:
            xu, _ = gmm.sample_dataset([u], n_gen, seed=s + 5000 + u)
            x_unseen_true_map[u] = xu.numpy()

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

        def eval_w2_batch(x_gen: torch.Tensor) -> float:
            x_np = x_gen.cpu().numpy()
            vals = []
            for idx_u, u in enumerate(unseen_list):
                sub = x_np[idx_u * n_gen : (idx_u + 1) * n_gen]
                if variant == "anisotropic":
                    vals.append(
                        wasserstein2_gaussian(
                            sub.mean(0), np.cov(sub, rowvar=False), gmm.species_means[u], gmm.species_covs[u]
                        )
                    )
                else:
                    vals.append(empirical_wasserstein2(sub, x_unseen_true_map[u]))
            return float(np.mean(vals))

        gen_t = torch.Generator(device=device).manual_seed(s + 100)
        eps_fn = lambda x, t, cond=None, m=mlp: m(x, t, cond)

        x_noise_start = sample_trunk_noise(n_u * n_gen, gmm.dim, device=device, generator=gen_t)
        x_noise_gen = ddim_sample(
            eps_fn=eps_fn, schedule=schedule, x_start=x_noise_start, t_start=schedule.T,
            num_steps=dcfg["num_steps"], eta=0.0, cond=cond_all, guidance_scale=dcfg["guidance_scale_mlp"],
        )
        n_w2 = eval_w2_batch(x_noise_gen)
        n_cap = sibling_capture_rate(
            x_noise_gen, seen_clf, src_y=nearest_all, seen_classes=gmm.seen_classes
        )["exact_source_capture"]

        rw2, rcap, gw2, gcap = [], [], [], []
        for t_h in t_grid:
            xr_starts, src_ys, xg_starts = [], [], []
            for idx_u, u in enumerate(unseen_list):
                f = int(gmm.species_family[u])
                xa, ya, gp = fam_cache[f]
                xr, sy = sample_trunk_real(xa, ya, n_gen, t_h, schedule, generator=gen_t)
                xr_starts.append(xr)
                src_ys.append(sy)
                xg = sample_trunk_gauss(xa, n_gen, t_h, schedule, cached_params=gp, seed=s + 1000 * t_h + idx_u)
                xg_starts.append(xg)

            xr_gen = ddim_sample(
                eps_fn=eps_fn, schedule=schedule, x_start=torch.cat(xr_starts, dim=0), t_start=t_h,
                num_steps=dcfg["num_steps"], eta=0.0, cond=cond_all, guidance_scale=dcfg["guidance_scale_mlp"],
            )
            xg_gen = ddim_sample(
                eps_fn=eps_fn, schedule=schedule, x_start=torch.cat(xg_starts, dim=0), t_start=t_h,
                num_steps=dcfg["num_steps"], eta=0.0, cond=cond_all, guidance_scale=dcfg["guidance_scale_mlp"],
            )
            rw2.append(eval_w2_batch(xr_gen))
            rcap.append(
                sibling_capture_rate(
                    xr_gen, seen_clf, src_y=torch.cat(src_ys, dim=0), seen_classes=gmm.seen_classes
                )["exact_source_capture"]
            )
            gw2.append(eval_w2_batch(xg_gen))
            gcap.append(
                sibling_capture_rate(
                    xg_gen, seen_clf, src_y=nearest_all, seen_classes=gmm.seen_classes
                )["exact_source_capture"]
            )

        real_w2_seeds.append(rw2)
        gauss_w2_seeds.append(gw2)
        noise_w2_seeds.append(n_w2)
        real_cap_seeds.append(rcap)
        gauss_cap_seeds.append(gcap)
        noise_cap_seeds.append(n_cap)

        log_experiment_result(
            str(ROOT / "results" / "results.csv"),
            f"phase1_task_f_{variant}",
            {**cfg, "variant": variant, "epochs": epochs, "hidden_dim": hidden_dim},
            f"toy_{variant}",
            s,
            {
                "t_ecls": t_ecls,
                "T_noise_w2": n_w2,
                "T_noise_cap": n_cap,
                "T_real_min_w2": min(rw2),
                "T_real_argmin_t": t_grid[int(np.argmin(rw2))],
                "T_gauss_min_w2": min(gw2),
                "T_gauss_argmin_t": t_grid[int(np.argmin(gw2))],
                "T_real_cap_low_t": rw2 and rcap[0],
                "T_gauss_cap_low_t": gcap[0],
            },
        )
        print(
            f"  seed {s}: T-noise={n_w2:.3f}, best T-real={min(rw2):.3f} (t={t_grid[int(np.argmin(rw2))]}), "
            f"best T-gauss={min(gw2):.3f} (t={t_grid[int(np.argmin(gw2))]}), "
            f"cap@low_t: real={rcap[0]:.3f} vs gauss={gcap[0]:.3f}"
        )

    return {
        "variant": variant,
        "real_w2": np.array(real_w2_seeds),
        "gauss_w2": np.array(gauss_w2_seeds),
        "noise_w2": np.array(noise_w2_seeds),
        "real_cap": np.array(real_cap_seeds),
        "gauss_cap": np.array(gauss_cap_seeds),
        "noise_cap": np.array(noise_cap_seeds),
        "ecls_lam": float(np.mean(ecls_lams)),
    }


def main() -> None:
    with open(ROOT / "configs" / "toy_gmm.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    schedule = CosineSchedule(T=cfg["diffusion"]["T"]).to(device)
    lam_grid = np.linspace(3.0, -7.0, 14)
    t_grid = []
    for tv in [schedule.t_from_log_snr(float(l)) for l in lam_grid]:
        if not t_grid or tv > t_grid[-1]:
            t_grid.append(int(tv))
    log_snrs = np.array([schedule.log_snr(t) for t in t_grid], dtype=np.float64)
    seeds = [0, 1, 2, 3, 4]

    res_aniso = run_variant("anisotropic", cfg, schedule, t_grid, log_snrs, seeds, device)
    res_t = run_variant("student_t", cfg, schedule, t_grid, log_snrs, seeds, device)

    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))

    def mean_se(a):
        return a.mean(axis=0), a.std(axis=0, ddof=1) / np.sqrt(a.shape[0])

    for row_idx, (res, w2_label) in enumerate(
        [
            (res_aniso, "Gaussian $W_2$ (exact cov)"),
            (res_t, "Empirical OT-$W_2$ (df=5)"),
        ]
    ):
        rm, rse = mean_se(res["real_w2"])
        gm, gse = mean_se(res["gauss_w2"])
        nm = float(np.mean(res["noise_w2"]))

        ax = axes[row_idx, 0]
        ax.errorbar(log_snrs, rm, yerr=rse, fmt="o-", capsize=3, label="T-real")
        ax.errorbar(log_snrs, gm, yerr=gse, fmt="s-", capsize=3, label="T-gauss")
        ax.axhline(nm, color="k", linestyle="--", label=f"T-noise ({nm:.3f})")
        ax.axvline(res["ecls_lam"], color="tab:green", linestyle="-.", label=f"E-cls ({res['ecls_lam']:.2f})")
        ax.invert_xaxis()
        ax.set_xlabel("Handover log-SNR (low noise -> high noise)")
        ax.set_ylabel(w2_label)
        ax.set_title(f"{res['variant']}: Fidelity (learned MLP, {len(seeds)} seeds)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

        crm, crse = mean_se(res["real_cap"])
        cgm, cgse = mean_se(res["gauss_cap"])
        cnm = float(np.mean(res["noise_cap"]))

        ax = axes[row_idx, 1]
        ax.errorbar(log_snrs, crm, yerr=crse, fmt="o-", capsize=3, label="T-real (vs source sibling)")
        ax.errorbar(log_snrs, cgm, yerr=cgse, fmt="s-", capsize=3, label="T-gauss (vs nearest sibling)")
        ax.axhline(cnm, color="k", linestyle="--", label=f"T-noise chance ({cnm:.3f})")
        ax.axvline(res["ecls_lam"], color="tab:green", linestyle="-.", label=f"E-cls ({res['ecls_lam']:.2f})")
        ax.invert_xaxis()
        ax.set_xlabel("Handover log-SNR (low noise -> high noise)")
        ax.set_ylabel("Sibling capture rate (at $t=0$)")
        ax.set_title(f"{res['variant']}: H4 Sibling Capture ({len(seeds)} seeds)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle(
        f"Task F: Non-Gaussian Toy Variants (Learned Denoiser Only, {len(seeds)} seeds [0..4], mean +/- SE)",
        fontsize=11,
    )
    fig.tight_layout()
    out_path = fig_dir / "phase1_task_f_nongaussian.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"\nSaved plot to {out_path}")


if __name__ == "__main__":
    main()

