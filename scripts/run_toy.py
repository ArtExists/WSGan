"""Phase 1 Toy GMM experiment: exact score oracle + learned MLP denoiser validation."""

import copy
import sys
from pathlib import Path
from typing import Dict, List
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

from src.diagnostics import log_experiment_result, sibling_capture_rate
from src.diffusion import CosineSchedule, ddim_sample
from src.gzsl import (
    assert_no_test_leakage,
    evaluate_linear_classifier,
    train_linear_classifier,
)
from src.model import FeatureDenoiserMLP
from src.split_time import estimate_split_e_cls, estimate_split_e_com
from src.toy_gmm import HierarchicalGMM, wasserstein2_gaussian
from src.trunks import (
    fit_gauss_trunk_params,
    sample_trunk_gauss,
    sample_trunk_noise,
    sample_trunk_real,
)


def train_toy_mlp(
    gmm: HierarchicalGMM,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    schedule: CosineSchedule,
    cfg: dict,
    seed: int,
) -> FeatureDenoiserMLP:
    torch.manual_seed(seed)
    mcfg = cfg["model"]
    attrs = torch.from_numpy(gmm.class_attrs)
    model = FeatureDenoiserMLP(
        feature_dim=gmm.dim,
        attr_dim=gmm.attr_dim,
        hidden_dim=mcfg["hidden_dim"],
        n_blocks=mcfg["n_blocks"],
        time_dim=mcfg["time_dim"],
        attr_emb_dim=mcfg["attr_emb_dim"],
    )
    ema_model = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=mcfg["lr"], weight_decay=1e-4)

    n = x_train.shape[0]
    bsz = mcfg["batch_size"]
    gen = torch.Generator().manual_seed(seed)
    ema = mcfg["ema_decay"]

    model.train()
    for _ in range(mcfg["epochs"]):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, bsz):
            idx = perm[i : i + bsz]
            x0 = x_train[idx]
            c = attrs[y_train[idx]]
            t = torch.randint(1, schedule.T + 1, (x0.shape[0],), generator=gen)
            xt, noise = schedule.q_sample(x0, t)
            drop_mask = torch.rand((x0.shape[0],), generator=gen) < mcfg["p_uncond"]
            pred = model(xt, t, c, drop_mask=drop_mask)
            loss = F.mse_loss(pred, noise)
            opt.zero_grad()
            loss.backward()
            opt.step()

            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.data.mul_(ema).add_(p.data, alpha=1.0 - ema)

    ema_model.eval()
    return ema_model


def eval_w2_vs_th(
    gmm: HierarchicalGMM,
    x_seen: torch.Tensor,
    y_seen: torch.Tensor,
    schedule: CosineSchedule,
    t_grid: List[int],
    eps_fn_factory,
    num_steps: int,
    guidance_scale: float,
    seen_clf: torch.nn.Module,
    n_gen: int = 300,
    seed: int = 0,
) -> Dict[str, dict]:
    true_cov = (gmm.sigma0 ** 2) * np.eye(gmm.dim)
    results = {
        "T-real": {"w2": [], "sib_cap": []},
        "T-gauss": {"w2": [], "sib_cap": []},
        "T-noise": None,
        "T-noise-sib_cap": None,
    }

    fam_cache = {}
    for f in range(gmm.n_families):
        fam_seen = [c for c in gmm.seen_classes if gmm.species_family[c] == f]
        mask = torch.isin(y_seen, torch.tensor(fam_seen, dtype=torch.long))
        x_anc = x_seen[mask]
        y_anc = y_seen[mask]
        fam_cache[f] = (x_anc, y_anc, fit_gauss_trunk_params(x_anc))

    gen_t = torch.Generator().manual_seed(seed + 100)
    w2_noise = []
    cap_noise = []
    for u in gmm.unseen_classes:
        f = int(gmm.species_family[u])
        fam_seen = [c for c in gmm.seen_classes if gmm.species_family[c] == f]
        x_start = sample_trunk_noise(n_gen, gmm.dim, generator=gen_t)
        x_gen = ddim_sample(
            eps_fn=eps_fn_factory(u),
            schedule=schedule,
            x_start=x_start,
            t_start=schedule.T,
            num_steps=num_steps,
            eta=0.0,
            cond=torch.from_numpy(gmm.class_attrs[u]).unsqueeze(0).expand(n_gen, -1),
            guidance_scale=guidance_scale,
        )
        x_np = x_gen.numpy()
        w2_noise.append(
            wasserstein2_gaussian(x_np.mean(axis=0), np.cov(x_np, rowvar=False), gmm.species_means[u], true_cov)
        )
        cap_noise.append(sibling_capture_rate(x_gen, seen_clf, trunk_seen_classes=fam_seen)["ancestor_capture"])
    results["T-noise"] = float(np.mean(w2_noise))
    results["T-noise-sib_cap"] = float(np.mean(cap_noise))

    for t_h in t_grid:
        w2_real_list, cap_real_list = [], []
        w2_gauss_list, cap_gauss_list = [], []
        for idx_u, u in enumerate(gmm.unseen_classes):
            f = int(gmm.species_family[u])
            fam_seen = [c for c in gmm.seen_classes if gmm.species_family[c] == f]
            x_anc, y_anc, g_params = fam_cache[f]
            cond = torch.from_numpy(gmm.class_attrs[u]).unsqueeze(0).expand(n_gen, -1)
            eps_fn = eps_fn_factory(u)

            # T-real
            xr_start, src_y = sample_trunk_real(x_anc, y_anc, n_gen, t_h, schedule, generator=gen_t)
            xr_gen = ddim_sample(
                eps_fn=eps_fn,
                schedule=schedule,
                x_start=xr_start,
                t_start=t_h,
                num_steps=num_steps,
                eta=0.0,
                cond=cond,
                guidance_scale=guidance_scale,
            )
            xr_np = xr_gen.numpy()
            w2_real_list.append(
                wasserstein2_gaussian(xr_np.mean(axis=0), np.cov(xr_np, rowvar=False), gmm.species_means[u], true_cov)
            )
            cap_real_list.append(sibling_capture_rate(xr_gen, seen_clf, src_y=src_y)["exact_source_capture"])

            # T-gauss
            xg_start = sample_trunk_gauss(
                x_anc, n_gen, t_h, schedule, cached_params=g_params, seed=seed + 1000 * t_h + idx_u
            )
            xg_gen = ddim_sample(
                eps_fn=eps_fn,
                schedule=schedule,
                x_start=xg_start,
                t_start=t_h,
                num_steps=num_steps,
                eta=0.0,
                cond=cond,
                guidance_scale=guidance_scale,
            )
            xg_np = xg_gen.numpy()
            w2_gauss_list.append(
                wasserstein2_gaussian(xg_np.mean(axis=0), np.cov(xg_np, rowvar=False), gmm.species_means[u], true_cov)
            )
            cap_gauss_list.append(sibling_capture_rate(xg_gen, seen_clf, trunk_seen_classes=fam_seen)["ancestor_capture"])

        results["T-real"]["w2"].append(float(np.mean(w2_real_list)))
        results["T-real"]["sib_cap"].append(float(np.mean(cap_real_list)))
        results["T-gauss"]["w2"].append(float(np.mean(w2_gauss_list)))
        results["T-gauss"]["sib_cap"].append(float(np.mean(cap_gauss_list)))

    return results


def eval_toy_gzsl_at_t(
    gmm: HierarchicalGMM,
    x_seen_tr: torch.Tensor,
    y_seen_tr: torch.Tensor,
    x_seen_te: torch.Tensor,
    y_seen_te: np.ndarray,
    x_unseen_te: torch.Tensor,
    y_unseen_te: np.ndarray,
    schedule: CosineSchedule,
    eps_fn_factory,
    trunk_type: str,
    t_h: int,
    num_steps: int,
    guidance_scale: float,
    n_gen: int,
    seed: int,
) -> Dict[str, float]:
    gen_t = torch.Generator().manual_seed(seed + 500)
    xs, ys = [], []
    for idx_u, u in enumerate(gmm.unseen_classes):
        f = int(gmm.species_family[u])
        fam_seen = [c for c in gmm.seen_classes if gmm.species_family[c] == f]
        mask = torch.isin(y_seen_tr, torch.tensor(fam_seen, dtype=torch.long))
        x_anc, y_anc = x_seen_tr[mask], y_seen_tr[mask]
        cond = torch.from_numpy(gmm.class_attrs[u]).unsqueeze(0).expand(n_gen, -1)
        if trunk_type == "T-noise":
            x_start = sample_trunk_noise(n_gen, gmm.dim, generator=gen_t)
            t_start = schedule.T
        elif trunk_type == "T-real":
            x_start, _ = sample_trunk_real(x_anc, y_anc, n_gen, t_h, schedule, generator=gen_t)
            t_start = t_h
        elif trunk_type == "T-gauss":
            x_start = sample_trunk_gauss(x_anc, n_gen, t_h, schedule, seed=seed + t_h + idx_u)
            t_start = t_h
        else:
            raise ValueError(trunk_type)

        x_gen = ddim_sample(
            eps_fn=eps_fn_factory(u),
            schedule=schedule,
            x_start=x_start,
            t_start=t_start,
            num_steps=num_steps,
            eta=0.0,
            cond=cond,
            guidance_scale=guidance_scale,
        )
        xs.append(x_gen)
        ys.append(torch.full((n_gen,), u, dtype=torch.long))

    x_all = torch.cat([x_seen_tr] + xs, dim=0)
    y_all = torch.cat([y_seen_tr] + ys, dim=0)
    clf = train_linear_classifier(x_all, y_all, gmm.n_classes, epochs=60, lr=1e-2, seed=seed)
    metrics, _ = evaluate_linear_classifier(
        clf, x_seen_te, y_seen_te, x_unseen_te, y_unseen_te, gmm.seen_classes, gmm.unseen_classes
    )
    return metrics


def run_single_seed(cfg: dict, seed: int) -> dict:
    tcfg = cfg["toy"]
    dcfg = cfg["diffusion"]
    scfg = cfg["split_time"]
    schedule = CosineSchedule(T=dcfg["T"])
    t_grid = [int(t) for t in cfg["t_h_grid"]]

    gmm = HierarchicalGMM(
        n_families=tcfg["n_families"],
        n_species_per_family=tcfg["n_species_per_family"],
        dim=tcfg["dim"],
        delta1=tcfg["delta1"],
        delta2=tcfg["delta2"],
        sigma0=tcfg["sigma0"],
        seed=seed,
    )
    assert_no_test_leakage(gmm.seen_classes, [], gmm.unseen_classes)

    x_seen, y_seen = gmm.sample_dataset(gmm.seen_classes, tcfg["n_train_per_class"], seed=seed)
    x_seen_te, y_seen_te = gmm.sample_dataset(gmm.seen_classes, tcfg["n_eval_per_class"], seed=seed + 10)
    x_unseen_te, y_unseen_te = gmm.sample_dataset(gmm.unseen_classes, tcfg["n_eval_per_class"], seed=seed + 20)

    analytic = gmm.analytic_split_times(schedule, n_grid=scfg["n_grid"], n_mc=6000, delta=scfg["delta"], seed=seed)

    fam0_mask = torch.isin(
        y_seen, torch.tensor([c for c in gmm.seen_classes if gmm.species_family[c] == 0])
    )
    t_ecls_sp, ecls_sp_curve = estimate_split_e_cls(
        x_seen[fam0_mask], y_seen[fam0_mask].numpy(), schedule, n_grid=scfg["n_grid"], delta=scfg["delta"], seed=seed
    )
    fam_labels = np.array([gmm.species_family[int(y)] for y in y_seen.numpy()])
    t_ecls_fam, _ = estimate_split_e_cls(
        x_seen, fam_labels, schedule, n_grid=scfg["n_grid"], delta=scfg["delta"], seed=seed
    )

    seen_clf = train_linear_classifier(x_seen, y_seen, num_classes=gmm.n_classes, epochs=60, lr=1e-2, seed=seed)

    def child_clf_fn(x_rec: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            logits = seen_clf(x_rec)
            fam0_seen = [c for c in gmm.seen_classes if gmm.species_family[c] == 0]
            sub = logits[:, fam0_seen]
            idx = torch.argmax(sub, dim=-1).cpu().numpy()
            return np.array([fam0_seen[i] for i in idx])

    t_ecom_sp, _ = estimate_split_e_com(
        x_seen[fam0_mask],
        y_seen[fam0_mask].numpy(),
        eps_uncond_fn=lambda x, t, cond: gmm.exact_eps_uncond_seen(x, t, schedule),
        child_classifier_fn=child_clf_fn,
        schedule=schedule,
        n_grid=15,
        k_restarts=scfg["e_com_restarts"],
        num_steps=dcfg["num_steps"],
        max_points=scfg["e_com_max_points"],
        seed=seed,
    )

    def oracle_eps_factory(u: int):
        def eps_fn(x: torch.Tensor, t: torch.Tensor, cond=None) -> torch.Tensor:
            if cond is None:
                return gmm.exact_eps_uncond_seen(x, t, schedule)
            return gmm.exact_eps_conditional(x, t, schedule, u)
        return eps_fn

    oracle_res = eval_w2_vs_th(
        gmm, x_seen, y_seen, schedule, t_grid, oracle_eps_factory,
        num_steps=dcfg["num_steps"],
        guidance_scale=dcfg["guidance_scale_oracle"],
        seen_clf=seen_clf,
        n_gen=tcfg["n_eval_per_class"],
        seed=seed,
    )

    mlp = train_toy_mlp(gmm, x_seen, y_seen, schedule, cfg, seed=seed)

    def mlp_eps_factory(u: int):
        return lambda x, t, cond=None: mlp(x, t, cond)

    mlp_res = eval_w2_vs_th(
        gmm, x_seen, y_seen, schedule, t_grid, mlp_eps_factory,
        num_steps=dcfg["num_steps"],
        guidance_scale=dcfg["guidance_scale_mlp"],
        seen_clf=seen_clf,
        n_gen=tcfg["n_eval_per_class"],
        seed=seed,
    )

    # GZSL H check at E-cls split time vs T-noise on the learned MLP
    gzsl_noise = eval_toy_gzsl_at_t(
        gmm, x_seen, y_seen, x_seen_te, y_seen_te.numpy(), x_unseen_te, y_unseen_te.numpy(),
        schedule, mlp_eps_factory, "T-noise", schedule.T, dcfg["num_steps"], dcfg["guidance_scale_mlp"], 200, seed,
    )
    gzsl_real = eval_toy_gzsl_at_t(
        gmm, x_seen, y_seen, x_seen_te, y_seen_te.numpy(), x_unseen_te, y_unseen_te.numpy(),
        schedule, mlp_eps_factory, "T-real", t_ecls_sp, dcfg["num_steps"], dcfg["guidance_scale_mlp"], 200, seed,
    )
    gzsl_gauss = eval_toy_gzsl_at_t(
        gmm, x_seen, y_seen, x_seen_te, y_seen_te.numpy(), x_unseen_te, y_unseen_te.numpy(),
        schedule, mlp_eps_factory, "T-gauss", t_ecls_sp, dcfg["num_steps"], dcfg["guidance_scale_mlp"], 200, seed,
    )

    summary = {
        "t_species_analytic": analytic["t_species"],
        "t_family_analytic": analytic["t_family"],
        "t_species_e_cls": t_ecls_sp,
        "t_family_e_cls": t_ecls_fam,
        "t_species_e_com": t_ecom_sp,
        "oracle_T_noise_w2": oracle_res["T-noise"],
        "oracle_T_real_min_w2": min(oracle_res["T-real"]["w2"]),
        "oracle_T_real_argmin_t": t_grid[int(np.argmin(oracle_res["T-real"]["w2"]))],
        "oracle_T_gauss_min_w2": min(oracle_res["T-gauss"]["w2"]),
        "oracle_T_gauss_argmin_t": t_grid[int(np.argmin(oracle_res["T-gauss"]["w2"]))],
        "mlp_T_noise_w2": mlp_res["T-noise"],
        "mlp_T_real_min_w2": min(mlp_res["T-real"]["w2"]),
        "mlp_T_real_argmin_t": t_grid[int(np.argmin(mlp_res["T-real"]["w2"]))],
        "mlp_T_gauss_min_w2": min(mlp_res["T-gauss"]["w2"]),
        "mlp_T_gauss_argmin_t": t_grid[int(np.argmin(mlp_res["T-gauss"]["w2"]))],
        "mlp_gzsl_H_noise": gzsl_noise["H"],
        "mlp_gzsl_H_real_at_ecls": gzsl_real["H"],
        "mlp_gzsl_H_gauss_at_ecls": gzsl_gauss["H"],
    }
    log_experiment_result(
        str(ROOT / "results" / "results.csv"),
        cfg["experiment_id"],
        cfg,
        cfg["dataset"],
        seed,
        summary,
    )
    return {
        "summary": summary,
        "analytic": analytic,
        "ecls_sp_curve": ecls_sp_curve,
        "oracle_res": oracle_res,
        "mlp_res": mlp_res,
    }


def main() -> None:
    cfg_path = ROOT / "configs" / "toy_gmm.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    t_grid = [int(t) for t in cfg["t_h_grid"]]
    seed_runs = [run_single_seed(cfg, int(s)) for s in cfg["seeds"]]

    keys = list(seed_runs[0]["summary"].keys())
    print("Phase 1 Toy Summary (mean +/- std across seeds", cfg["seeds"], "):")
    for k in keys:
        vals = [r["summary"][k] for r in seed_runs]
        print(f"  {k}: {np.mean(vals):.4f} +/- {np.std(vals):.4f}")

    # Aggregate curves for Fig 2
    def stack_curve(mode_key: str, trunk: str, metric: str) -> tuple:
        arr = np.array([r[mode_key][trunk][metric] for r in seed_runs], dtype=np.float64)
        return arr.mean(axis=0), arr.std(axis=0)

    or_real_m, or_real_s = stack_curve("oracle_res", "T-real", "w2")
    or_gauss_m, or_gauss_s = stack_curve("oracle_res", "T-gauss", "w2")
    or_noise_m = float(np.mean([r["oracle_res"]["T-noise"] for r in seed_runs]))

    mlp_real_m, mlp_real_s = stack_curve("mlp_res", "T-real", "w2")
    mlp_gauss_m, mlp_gauss_s = stack_curve("mlp_res", "T-gauss", "w2")
    mlp_noise_m = float(np.mean([r["mlp_res"]["T-noise"] for r in seed_runs]))

    sib_real_m, sib_real_s = stack_curve("mlp_res", "T-real", "sib_cap")
    sib_gauss_m, sib_gauss_s = stack_curve("mlp_res", "T-gauss", "sib_cap")

    t_sp_an = int(round(np.mean([r["summary"]["t_species_analytic"] for r in seed_runs])))
    t_fam_an = int(round(np.mean([r["summary"]["t_family_analytic"] for r in seed_runs])))
    t_ecls_sp = int(round(np.mean([r["summary"]["t_species_e_cls"] for r in seed_runs])))
    t_ecom_sp = int(round(np.mean([r["summary"]["t_species_e_com"] for r in seed_runs])))

    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    ax = axes[0]
    ax.errorbar(t_grid, or_real_m, yerr=or_real_s, fmt="o-", capsize=3, label="T-real")
    ax.errorbar(t_grid, or_gauss_m, yerr=or_gauss_s, fmt="s-", capsize=3, label="T-gauss")
    ax.axhline(or_noise_m, color="k", linestyle="--", label=f"T-noise ({or_noise_m:.2f})")
    ax.axvline(t_sp_an, color="tab:red", linestyle=":", label=f"Analytic species ({t_sp_an})")
    ax.axvline(t_ecls_sp, color="tab:green", linestyle="-.", label=f"E-cls ({t_ecls_sp})")
    ax.axvline(t_ecom_sp, color="tab:purple", linestyle="--", label=f"E-com ({t_ecom_sp})")
    ax.set_title("Toy GMM: Exact Score Oracle")
    ax.set_xlabel("Handover time $t_h$")
    ax.set_ylabel("$W_2$ to true unseen Gaussian")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.errorbar(t_grid, mlp_real_m, yerr=mlp_real_s, fmt="o-", capsize=3, label="T-real")
    ax.errorbar(t_grid, mlp_gauss_m, yerr=mlp_gauss_s, fmt="s-", capsize=3, label="T-gauss")
    ax.axhline(mlp_noise_m, color="k", linestyle="--", label=f"T-noise ({mlp_noise_m:.2f})")
    ax.axvline(t_sp_an, color="tab:red", linestyle=":", label=f"Analytic species ({t_sp_an})")
    ax.axvline(t_ecls_sp, color="tab:green", linestyle="-.", label=f"E-cls ({t_ecls_sp})")
    ax.set_title("Toy GMM: Learned MLP Denoiser")
    ax.set_xlabel("Handover time $t_h$")
    ax.set_ylabel("$W_2$ to true unseen Gaussian")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
    an0 = seed_runs[0]["analytic"]
    ecls0 = seed_runs[0]["ecls_sp_curve"]
    ax.plot(an0["t"], an0["acc_species"], label="Bayes species acc")
    ax.plot(an0["t"], an0["acc_family"], label="Bayes family acc")
    ax.plot(ecls0["t"], ecls0["bal_acc"], "--", label="E-cls species")
    ax.errorbar(t_grid, sib_real_m, yerr=sib_real_s, fmt="o-", capsize=3, label="Source capture (T-real)")
    ax.errorbar(t_grid, sib_gauss_m, yerr=sib_gauss_s, fmt="s-", capsize=3, label="Ancestor capture (T-gauss)")
    ax.axvline(t_sp_an, color="tab:red", linestyle=":")
    ax.axvline(t_fam_an, color="tab:orange", linestyle=":")
    ax.set_title("Split Curves & Sibling Capture")
    ax.set_xlabel("Diffusion time $t$")
    ax.set_ylabel("Accuracy / Rate")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out_plot = fig_dir / "phase1_toy_gate.png"
    fig.savefig(out_plot, dpi=160)
    plt.close(fig)
    print(f"Saved plot to {out_plot}")


if __name__ == "__main__":
    main()
