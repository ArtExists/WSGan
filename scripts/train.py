"""Train the feature diffusion model on xlsa17 (val or test mode) and evaluate T-noise."""

import argparse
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

from src.data import load_xlsa17_split
from src.diagnostics import log_experiment_result
from src.diffusion import CosineSchedule, ddim_sample
from src.gzsl import evaluate_linear_classifier, train_linear_classifier
from src.model import FeatureDenoiserMLP
from src.trunks import sample_trunk_noise


@torch.no_grad()
def eval_val_denoising_loss(
    model: torch.nn.Module,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    attrs: torch.Tensor,
    schedule: CosineSchedule,
    seed: int,
    n_repeats: int = 5,
) -> tuple:
    """Compute overall and high-noise (t in [800, T]) denoising MSE on held-out seen data."""
    device = x_val.device
    gen = torch.Generator(device=device).manual_seed(seed + 9999)
    all_losses, hi_losses = [], []
    c_val = attrs[y_val]

    for _ in range(n_repeats):
        t_all = torch.randint(1, schedule.T + 1, (x_val.shape[0],), generator=gen, device=device)
        eps_all = torch.randn(x_val.shape, generator=gen, device=device, dtype=x_val.dtype)
        xt_all, _ = schedule.q_sample(x_val, t_all, noise=eps_all)
        pred_all = model(xt_all, t_all, c_val)
        all_losses.append(float(F.mse_loss(pred_all, eps_all).item()))

        t_hi = torch.randint(800, schedule.T + 1, (x_val.shape[0],), generator=gen, device=device)
        eps_hi = torch.randn(x_val.shape, generator=gen, device=device, dtype=x_val.dtype)
        xt_hi, _ = schedule.q_sample(x_val, t_hi, noise=eps_hi)
        pred_hi = model(xt_hi, t_hi, c_val)
        hi_losses.append(float(F.mse_loss(pred_hi, eps_hi).item()))

    return float(np.mean(all_losses)), float(np.mean(hi_losses))


@torch.no_grad()
def synthesize_t_noise(
    model: torch.nn.Module,
    unseen_classes: list,
    attrs: torch.Tensor,
    schedule: CosineSchedule,
    feat_dim: int,
    n_per_class: int,
    num_steps: int,
    guidance_scale: float,
    seed: int,
    device: torch.device,
) -> tuple:
    gen = torch.Generator(device=device).manual_seed(seed + 100)
    n_u = len(unseen_classes)
    x_start = sample_trunk_noise(n_u * n_per_class, feat_dim, device=device, generator=gen)
    cond = torch.cat([attrs[u].unsqueeze(0).expand(n_per_class, -1) for u in unseen_classes], dim=0)
    x_gen = ddim_sample(
        eps_fn=lambda x, t, c=None: model(x, t, c),
        schedule=schedule,
        x_start=x_start,
        t_start=schedule.T,
        num_steps=num_steps,
        eta=0.0,
        cond=cond,
        guidance_scale=guidance_scale,
    )
    y_gen = torch.cat(
        [torch.full((n_per_class,), int(u), device=device, dtype=torch.long) for u in unseen_classes],
        dim=0,
    )
    return x_gen, y_gen


def train_one_seed(cfg: dict, seed: int, device: torch.device) -> None:
    ds = cfg["dataset"]
    mode = cfg["mode"]
    ff = cfg.get("feature_file")
    split = load_xlsa17_split(ds, mode=mode, feature_file=None if ff is None else str(ROOT / ff))
    dcfg = cfg["diffusion"]
    mcfg = cfg["model"]

    schedule = CosineSchedule(T=dcfg["T"]).to(device)
    x_tr = split.x_seen_train.to(device)
    y_tr = split.y_seen_train.to(device)
    x_te_seen = split.x_seen_test.to(device)
    y_te_seen_t = torch.from_numpy(split.y_seen_test).to(device)
    x_te_unseen = split.x_unseen_test.to(device)
    attrs = split.class_attrs.to(device)

    torch.manual_seed(seed)
    model = FeatureDenoiserMLP(
        feature_dim=x_tr.shape[1],
        attr_dim=attrs.shape[1],
        hidden_dim=mcfg["hidden_dim"],
        n_blocks=mcfg["n_blocks"],
        time_dim=mcfg["time_dim"],
        attr_emb_dim=mcfg["attr_emb_dim"],
        dropout=mcfg.get("dropout", 0.0),
    ).to(device)
    ema_model = copy.deepcopy(model)
    opt = torch.optim.AdamW(
        model.parameters(), lr=mcfg["lr"], weight_decay=mcfg.get("weight_decay", 1e-4)
    )

    n = x_tr.shape[0]
    bsz = mcfg["batch_size"]
    epochs = mcfg["epochs"]
    ema = mcfg["ema_decay"]
    eval_every = mcfg.get("eval_every", 50)
    gen = torch.Generator(device=device).manual_seed(seed)

    hist_epochs, hist_tr_loss, hist_val_loss, hist_val_hi = [], [], [], []
    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    save_epochs = set(int(e) for e in mcfg.get("save_epochs", [])) | {epochs}
    snapshots = {}  # epoch -> EMA state dict (CPU)

    print(
        f"Training {ds} ({mode}) seed={seed} on {device}: "
        f"seen_train={n}, seen_test={x_te_seen.shape[0]}, unseen_test={x_te_unseen.shape[0]}",
        flush=True,
    )

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen, device=device)
        ep_losses = []
        for i in range(0, n, bsz):
            idx = perm[i : i + bsz]
            x0 = x_tr[idx]
            c = attrs[y_tr[idx]]
            t = torch.randint(1, schedule.T + 1, (x0.shape[0],), generator=gen, device=device)
            xt, eps = schedule.q_sample(x0, t)
            dm = torch.rand((x0.shape[0],), generator=gen, device=device) < mcfg["p_uncond"]
            pred = model(xt, t, c, drop_mask=dm)
            loss = F.mse_loss(pred, eps)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_losses.append(float(loss.item()))

            with torch.no_grad():
                for pe, p in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(ema).add_(p.data, alpha=1.0 - ema)

        if ep in save_epochs:
            snapshots[ep] = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

        if ep % eval_every == 0 or ep == 1 or ep == epochs:
            ema_model.eval()
            val_all, val_hi = eval_val_denoising_loss(
                ema_model, x_te_seen, y_te_seen_t, attrs, schedule, seed=seed
            )
            tr_m = float(np.mean(ep_losses))
            hist_epochs.append(ep)
            hist_tr_loss.append(tr_m)
            hist_val_loss.append(val_all)
            hist_val_hi.append(val_hi)
            if val_all < best_val_loss:
                best_val_loss = val_all
                best_epoch = ep
                best_state = copy.deepcopy(ema_model.state_dict())
            print(
                f"  epoch {ep:4d}/{epochs}: train_loss={tr_m:.4f}, "
                f"val_loss={val_all:.4f}, val_hi_t[800..1000]={val_hi:.4f}",
                flush=True,
            )

    select = mcfg.get("select_checkpoint", "final")
    ecfg = cfg["eval_t_noise"]
    num_total_classes = attrs.shape[0]

    def eval_grid(tag_epoch: int) -> tuple:
        """T-noise grid over (w, N) on validation classes; logs one results row per setting."""
        ema_model.eval()
        best = (-1.0, None, None)
        print(f"\nT-noise {mode} evaluation ({ds}, seed={seed}, checkpoint epoch {tag_epoch}):", flush=True)
        for w in ecfg["guidance_scales"]:
            for n_gen in ecfg["n_per_class"]:
                x_syn, y_syn = synthesize_t_noise(
                    ema_model, split.unseen_classes, attrs, schedule,
                    x_tr.shape[1], n_gen, dcfg["num_steps"], w, seed, device,
                )
                clf = train_linear_classifier(
                    torch.cat([x_tr, x_syn], dim=0), torch.cat([y_tr, y_syn], dim=0),
                    num_classes=num_total_classes, epochs=ecfg["clf_epochs"],
                    batch_size=ecfg["clf_batch_size"], lr=ecfg["clf_lr"],
                    weight_decay=ecfg["clf_weight_decay"], seed=seed, device=device,
                )
                metrics, _ = evaluate_linear_classifier(
                    clf, x_te_seen, split.y_seen_test, x_te_unseen, split.y_unseen_test,
                    split.seen_classes, split.unseen_classes,
                )
                print(
                    f"  ep={tag_epoch} w={w:.1f}, N={n_gen:3d}: U={metrics['U']*100:.2f}%, "
                    f"S={metrics['S']*100:.2f}%, H={metrics['H']*100:.2f}%, ZSL={metrics['ZSL']*100:.2f}%",
                    flush=True,
                )
                log_experiment_result(
                    str(ROOT / "results" / "results.csv"),
                    f"{cfg['experiment_id']}_ep{tag_epoch}_tnoise_w{w}_N{n_gen}",
                    {**cfg, "w": w, "N": n_gen, "ckpt_epoch": tag_epoch},
                    ds,
                    seed,
                    {"mode": mode, "w": w, "N": n_gen, "ckpt_epoch": tag_epoch, "checkpoint_rule": select,
                     "val_loss_at_epoch": hist_val_loss[hist_epochs.index(tag_epoch)]
                     if tag_epoch in hist_epochs else None, **metrics},
                )
                if metrics["H"] > best[0]:
                    best = (metrics["H"], (w, n_gen), metrics)
        return best

    if select == "val_h":
        # Training length is a hyperparameter chosen on VALIDATION classes (val_loc) by the
        # pure-noise GZSL H. Never used in test mode, where the epoch count is frozen from val.
        assert mode == "val", "select_checkpoint=val_h is a tuning rule: validation mode only."
        selection = {}
        for ep_c in sorted(snapshots):
            ema_model.load_state_dict(snapshots[ep_c])
            h, cfg_best, m = eval_grid(ep_c)
            selection[ep_c] = {"H": h, "w": cfg_best[0], "N": cfg_best[1], **m}
        sel_epoch = max(selection, key=lambda e: selection[e]["H"])
        sel_state = snapshots[sel_epoch]
        print("\nCheckpoint selection by validation H (T-noise):", flush=True)
        for e in sorted(selection):
            r = selection[e]
            print(f"  epoch {e:5d}: best H={r['H']*100:.2f} (w={r['w']}, N={r['N']})"
                  + ("   <- selected" if e == sel_epoch else ""), flush=True)
    elif select == "best_val":
        sel_epoch, sel_state, selection = best_epoch, best_state, None
    else:
        sel_epoch, sel_state, selection = epochs, copy.deepcopy(ema_model.state_dict()), None

    ckpt_dir = ROOT / cfg.get("checkpoint_dir", "data/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{ds.lower()}{cfg.get('name_suffix', '')}_{mode}_seed{seed}.pt"
    torch.save(
        {
            "ema_state_dict": snapshots.get(epochs, ema_model.state_dict()),
            "best_val_ema_state_dict": best_state,
            "best_val_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "selected_state_dict": sel_state,
            "selected_epoch": sel_epoch,
            "selection_rule": select,
            "selection_table": selection,
            "config": cfg,
            "seed": seed,
            "history": {
                "epochs": hist_epochs,
                "train_loss": hist_tr_loss,
                "val_loss": hist_val_loss,
                "val_hi_loss": hist_val_hi,
            },
        },
        ckpt_path,
    )
    print(f"Saved checkpoint to {ckpt_path} (selected epoch {sel_epoch}, rule {select})", flush=True)

    if select != "val_h":
        ema_model.load_state_dict(sel_state)
        h, cfg_best, m = eval_grid(sel_epoch)
        print(f"Best T-noise {mode} H: {h*100:.2f}% at w={cfg_best[0]}, N={cfg_best[1]}", flush=True)

    # Plot validation denoising loss curve
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(7, 4.5))
    ax.plot(hist_epochs, hist_tr_loss, label="Seen train loss (all t)")
    ax.plot(hist_epochs, hist_val_loss, "o-", markersize=3, label="Seen val loss (all t)")
    ax.plot(hist_epochs, hist_val_hi, "s--", markersize=3, label="Seen val loss (t in [800, 1000])")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Denoising MSE loss")
    ax.set_title(f"{ds} ({mode}) Feature Diffusion Training Curve (seed={seed}, EMA=0.999)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plot_path = fig_dir / f"{cfg['experiment_id']}_loss_seed{seed}.png"
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    print(f"Saved loss curve to {plot_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/cub_val.yaml")
    parser.add_argument("--seed", type=int, default=None, help="train only this seed (default: all in config)")
    args = parser.parse_args()
    with open(ROOT / args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = cfg["seeds"] if args.seed is None else [args.seed]
    for s in seeds:
        train_one_seed(cfg, int(s), device)


if __name__ == "__main__":
    main()

