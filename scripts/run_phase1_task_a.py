"""Task A diagnostic: debug E-com on exact score oracle and learned MLP."""

import copy
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.diagnostics import log_experiment_result
from src.diffusion import CosineSchedule, ddim_sample
from src.gzsl import train_linear_classifier
from src.model import FeatureDenoiserMLP
from src.split_time import estimate_split_e_cls, estimate_split_e_com
from src.toy_gmm import HierarchicalGMM


def main() -> None:
    with open(ROOT / "configs" / "toy_gmm.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tcfg = cfg["toy"]
    dcfg = cfg["diffusion"]
    scfg = cfg["split_time"]
    schedule = CosineSchedule(T=dcfg["T"]).to(device)
    seed = 0

    gmm = HierarchicalGMM(
        n_families=tcfg["n_families"],
        n_species_per_family=tcfg["n_species_per_family"],
        dim=tcfg["dim"],
        delta1=tcfg["delta1"],
        delta2=tcfg["delta2"],
        sigma0=tcfg["sigma0"],
        seed=seed,
    )
    x_seen, y_seen = gmm.sample_dataset(gmm.seen_classes, tcfg["n_train_per_class"], seed=seed)
    x_seen_te, y_seen_te = gmm.sample_dataset(gmm.seen_classes, tcfg["n_eval_per_class"], seed=seed + 10)
    x_seen = x_seen.to(device)
    y_seen = y_seen.to(device)
    x_seen_te = x_seen_te.to(device)

    # Train seen-only species classifier (outputs mapped to all 12 IDs, trained only on 8 seen classes)
    seen_clf = train_linear_classifier(
        x_seen, y_seen, num_classes=gmm.n_classes, epochs=120, lr=1e-2, seed=seed, device=device
    )
    with torch.no_grad():
        logits_clean = seen_clf(x_seen_te)
        seen_arr = np.array(gmm.seen_classes, dtype=np.int64)
        pred_all_seen = seen_arr[torch.argmax(logits_clean[:, seen_arr], dim=-1).cpu().numpy()]
        clean_acc_all_seen = float(np.mean(pred_all_seen == y_seen_te.numpy()))

        fam0_seen = [c for c in gmm.seen_classes if gmm.species_family[c] == 0]
        fam0_te_mask = np.isin(y_seen_te.numpy(), fam0_seen)
        pred_fam0 = np.array(fam0_seen)[torch.argmax(logits_clean[fam0_te_mask][:, fam0_seen], dim=-1).cpu().numpy()]
        clean_acc_fam0 = float(np.mean(pred_fam0 == y_seen_te.numpy()[fam0_te_mask]))

    print("=== Task A: E-com Settings ===")
    print(f"  device: {device}")
    print(f"  k_restarts (default): {scfg['e_com_restarts']}")
    print(f"  decided_thresh (default): 11/{scfg['e_com_restarts']} (91.7%)")
    print(f"  classifier: LinearSoftmaxClassifier trained on seen classes only, argmax restricted to fam0 seen children {fam0_seen}")
    print(f"  clean accuracy on all seen test samples: {clean_acc_all_seen*100:.2f}%")
    print(f"  clean accuracy on fam0 seen test samples: {clean_acc_fam0*100:.2f}%")
    print(f"  attributes during reverse E-com: cond=None (unconditional / null attributes)")

    fam0_mask = torch.isin(y_seen, torch.tensor(fam0_seen, device=device))
    x_fam0 = x_seen[fam0_mask]
    y_fam0 = y_seen[fam0_mask].cpu().numpy()

    def child_clf_fn(x_rec: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            logits = seen_clf(x_rec.to(device))
            sub = logits[:, fam0_seen]
            idx = torch.argmax(sub, dim=-1).cpu().numpy()
            return np.array([fam0_seen[i] for i in idx])

    analytic = gmm.analytic_split_times(schedule, n_grid=30, n_mc=6000, delta=0.05, seed=seed)
    t_ecls, _ = estimate_split_e_cls(x_fam0, y_fam0, schedule, n_grid=30, delta=0.05, seed=seed)
    print(f"\nReference splits: analytic={analytic['t_species']} (logSNR={schedule.log_snr(analytic['t_species']):.2f}), E-cls={t_ecls} (logSNR={schedule.log_snr(t_ecls):.2f})")

    # Sweep threshold ratio and k on ORACLE score
    oracle_uncond = lambda x, t, cond=None: gmm.exact_eps_uncond_seen(x, t, schedule)
    ratios = [("9/12", 9.0 / 12.0), ("10/12", 10.0 / 12.0), ("11/12", 11.0 / 12.0), ("12/12", 12.0 / 12.0)]
    ks = [12, 32, 64]

    print("\n=== E-com on ORACLE score (n_grid=25, eta=0.0) ===")
    oracle_table = {}
    for k in ks:
        oracle_table[k] = {}
        for label, r in ratios:
            thresh = int(np.ceil(r * k)) if label != "12/12" else k
            # Exact match for k=12, proportional rounding for 32/64
            if k == 12:
                thresh = int(round(r * 12))
            elif label == "9/12":
                thresh = int(round(0.75 * k))
            elif label == "10/12":
                thresh = int(round((10.0 / 12.0) * k))
            elif label == "11/12":
                thresh = int(round((11.0 / 12.0) * k))
            else:
                thresh = k
            t_a, curve = estimate_split_e_com(
                x_fam0,
                y_fam0,
                eps_uncond_fn=oracle_uncond,
                child_classifier_fn=child_clf_fn,
                schedule=schedule,
                n_grid=25,
                k_restarts=k,
                num_steps=dcfg["num_steps"],
                decided_thresh=thresh,
                max_points=48,
                seed=seed,
            )
            oracle_table[k][label] = (t_a, thresh, schedule.log_snr(t_a))
            print(f"  k={k:2d}, thresh={label} ({thresh:2d}/{k:2d}): t_a={t_a:4d} (logSNR={schedule.log_snr(t_a):6.2f})")

    # Also check single-restart unconditional accuracy curve vs t on ORACLE
    _, c1 = estimate_split_e_com(
        x_fam0, y_fam0, oracle_uncond, child_clf_fn, schedule,
        n_grid=25, k_restarts=32, num_steps=dcfg["num_steps"], decided_thresh=32, max_points=48, seed=seed
    )
    # Compute single-restart per-point survival rate directly
    print("\nOracle E-com frac_decided across t (k=32, thresh=29/32 vs 24/32):")
    for t_val, f_val in zip(c1["t"], c1["frac_decided"]):
        print(f"  t={int(t_val):4d} (logSNR={schedule.log_snr(int(t_val)):6.2f}): frac_decided(32/32)={f_val:.3f}")

    # Train learned MLP (current budget) and run E-com
    torch.manual_seed(seed)
    mcfg = cfg["model"]
    attrs = torch.from_numpy(gmm.class_attrs).to(device)
    mlp = FeatureDenoiserMLP(
        gmm.dim, gmm.attr_dim, mcfg["hidden_dim"], mcfg["n_blocks"], mcfg["time_dim"], mcfg["attr_emb_dim"]
    ).to(device)
    ema_mlp = copy.deepcopy(mlp)
    opt = torch.optim.AdamW(mlp.parameters(), lr=mcfg["lr"], weight_decay=1e-4)
    gen = torch.Generator(device=device).manual_seed(seed)
    for _ in range(mcfg["epochs"]):
        perm = torch.randperm(x_seen.shape[0], generator=gen, device=device)
        for i in range(0, x_seen.shape[0], mcfg["batch_size"]):
            idx = perm[i : i + mcfg["batch_size"]]
            x0 = x_seen[idx]
            c = attrs[y_seen[idx]]
            t = torch.randint(1, schedule.T + 1, (x0.shape[0],), generator=gen, device=device)
            xt, eps = schedule.q_sample(x0, t)
            dm = torch.rand((x0.shape[0],), generator=gen, device=device) < mcfg["p_uncond"]
            loss = F.mse_loss(mlp(xt, t, c, drop_mask=dm), eps)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                for pe, p in zip(ema_mlp.parameters(), mlp.parameters()):
                    pe.data.mul_(mcfg["ema_decay"]).add_(p.data, alpha=1.0 - mcfg["ema_decay"])
    ema_mlp.eval()

    print("\n=== E-com on LEARNED MLP (cond=None, n_grid=25) ===")
    mlp_uncond = lambda x, t, cond=None: ema_mlp(x, t, None)
    mlp_table = {}
    for k in [12, 32]:
        mlp_table[k] = {}
        for label, r in ratios:
            thresh = k if label == "12/12" else int(round(r * k))
            t_a, _ = estimate_split_e_com(
                x_fam0, y_fam0, mlp_uncond, child_clf_fn, schedule,
                n_grid=25, k_restarts=k, num_steps=dcfg["num_steps"], decided_thresh=thresh, max_points=48, seed=seed
            )
            mlp_table[k][label] = (t_a, thresh, schedule.log_snr(t_a))
            print(f"  k={k:2d}, thresh={label} ({thresh:2d}/{k:2d}): t_a={t_a:4d} (logSNR={schedule.log_snr(t_a):6.2f})")

    log_experiment_result(
        str(ROOT / "results" / "results.csv"),
        "phase1_task_a_ecom_debug",
        cfg,
        "toy_gmm",
        seed,
        {
            "clean_acc_all_seen": clean_acc_all_seen,
            "clean_acc_fam0": clean_acc_fam0,
            "oracle_k12_11_12": oracle_table[12]["11/12"][0],
            "oracle_k12_9_12": oracle_table[12]["9/12"][0],
            "oracle_k64_59_64": oracle_table[64]["11/12"][0],
            "mlp_k12_11_12": mlp_table[12]["11/12"][0],
            "mlp_k12_9_12": mlp_table[12]["9/12"][0],
        },
    )


if __name__ == "__main__":
    main()

