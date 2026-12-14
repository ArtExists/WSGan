"""Phase 3: estimate split times t_a (E-cls, E-com) for the tree nodes used by unseen classes.

Uses seen-train features only (val mode: train_loc seen classes). Writes
results/split_times_<dataset>_<mode>_seed<k>.json and a per-node curve figure.
"""

import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from phase3_common import (
    ds_name,
    ROOT, child_labels_for_node, load_cfg, load_denoiser, load_split_and_tree,
    required_split_nodes, save_json, schedule_for, seen_names, train_seen_classifier,
)
from src.diagnostics import log_experiment_result
from src.split_time import estimate_split_e_cls, estimate_split_e_com


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/cub_val_phase3.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-ecom", action="store_true")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    scfg = cfg["split_time"]
    seed = args.seed
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split, tree = load_split_and_tree(cfg)
    schedule = schedule_for(cfg, device)
    x = split.x_seen_train.to(device)
    y = split.y_seen_train.to(device)
    seen = set(seen_names(split))

    need = required_split_nodes(split, tree)
    print(f"{cfg['dataset']} {cfg['mode']}: {len(split.unseen_classes)} unseen classes use "
          f"{len(need)} split nodes", flush=True)

    model = None
    clf = None
    if not args.skip_ecom:
        model = load_denoiser(cfg, seed, x.shape[1], split.class_attrs.shape[1], device)
        clf = train_seen_classifier(split, x, y, cfg, seed)
        seen_arr = torch.tensor(split.seen_classes, device=device)

    out = {"dataset": cfg["dataset"], "mode": cfg["mode"], "seed": seed, "config": scfg, "nodes": {}}
    for node, users in sorted(need.items(), key=lambda kv: tree.depth(kv[0])):
        x_a, child, cls_to_child = child_labels_for_node(node, tree, split, x, y)
        n_kids = len(set(child.tolist()))
        t0 = time.time()
        t_cls, curve_cls = estimate_split_e_cls(
            x_a, child, schedule, n_grid=scfg["n_grid"], delta=scfg["delta"],
            seed=seed, backend="torch", max_iter=scfg.get("probe_max_iter", 300),
            n_noise_draws=scfg.get("e_cls_noise_draws", 1), null_z=scfg.get("e_cls_null_z"),
        )
        rec = {
            "depth": tree.depth(node), "n_children": n_kids, "n_samples": int(len(child)),
            "unseen_users": users, "t_e_cls": t_cls, "log_snr_e_cls": schedule.log_snr(t_cls),
            "curve_e_cls": curve_cls,
            # delta sensitivity from the same curve (no refit needed)
            "t_e_cls_by_delta": {},
        }
        chance = 1.0 / n_kids
        z = scfg.get("e_cls_null_z")
        for d in scfg.get("delta_sensitivity", []):
            ts, acc = curve_cls["t"], curve_cls["bal_acc"]
            thr_d = chance + (d if z is None else max(d, z * curve_cls["se0"]))
            t_d = int(ts[-1])
            for i in range(len(ts)):
                if np.all(acc[i:] <= thr_d):
                    t_d = int(ts[i])
                    break
            rec["t_e_cls_by_delta"][str(d)] = t_d

        if model is not None:
            kid_cls = torch.tensor(sorted(cls_to_child), device=device)
            kid_map = np.array([cls_to_child[int(c)] for c in kid_cls.cpu().numpy()])

            @torch.no_grad()
            def child_clf(z: torch.Tensor, kid_cls=kid_cls, kid_map=kid_map) -> np.ndarray:
                logits = clf(z)[:, kid_cls]
                return kid_map[torch.argmax(logits, dim=1).cpu().numpy()]

            t_com, curve_com = estimate_split_e_com(
                x_a, child, lambda z, t, c=None: model(z, t, c), child_clf, schedule,
                n_grid=scfg["e_com_grid"], k_restarts=scfg["e_com_restarts"],
                num_steps=cfg["train"]["diffusion"]["num_steps"],
                decided_thresh=scfg["e_com_decided"], max_points=scfg["e_com_max_points"], seed=seed,
            )
            rec.update({"t_e_com": t_com, "log_snr_e_com": schedule.log_snr(t_com), "curve_e_com": curve_com})

        out["nodes"][node] = rec
        print(f"  {node:>12s} (depth {rec['depth']}, {n_kids} kids, n={len(child)}): "
              f"E-cls t={t_cls} (logSNR {rec['log_snr_e_cls']:+.2f})"
              + (f", E-com t={rec['t_e_com']} (logSNR {rec['log_snr_e_com']:+.2f})" if "t_e_com" in rec else "")
              + f"  margin={curve_cls['margin']:.3f} [{time.time() - t0:.0f}s]", flush=True)

    tag = f"{ds_name(cfg)}_{cfg['mode']}_seed{seed}"
    path = ROOT / "results" / f"split_times_{tag}.json"
    save_json(out, path)
    print(f"Saved {path}")

    nodes = out["nodes"]
    summary = {
        "n_nodes": len(nodes),
        "median_t_e_cls": float(np.median([r["t_e_cls"] for r in nodes.values()])),
        "median_log_snr_e_cls": float(np.median([r["log_snr_e_cls"] for r in nodes.values()])),
    }
    if model is not None:
        summary["median_t_e_com"] = float(np.median([r["t_e_com"] for r in nodes.values()]))
        summary["median_log_snr_e_com"] = float(np.median([r["log_snr_e_com"] for r in nodes.values()]))
    log_experiment_result(str(ROOT / "results" / "results.csv"), f"phase3_split_times_{tag}",
                          cfg, cfg["dataset"], seed, summary)

    # Figure: E-cls balanced-accuracy curves (normalized by chance) colored by node depth
    fig, axes = plt.subplots(1, 2 if model is not None else 1, figsize=(12 if model is not None else 6.5, 4.5))
    axes = np.atleast_1d(axes)
    cmap = plt.get_cmap("viridis")
    for node, r in nodes.items():
        c = cmap(r["depth"] / 4.0)
        cc = r["curve_e_cls"]
        axes[0].plot(cc["log_snr"], (np.asarray(cc["bal_acc"]) - 1.0 / r["n_children"]) / cc["margin"],
                     color=c, alpha=0.6, lw=1)
        if model is not None:
            ce = r["curve_e_com"]
            axes[1].plot(ce["log_snr"], ce["frac_decided"], color=c, alpha=0.6, lw=1)
    axes[0].axhline(1.0, ls="--", c="k", lw=0.8)
    axes[0].set_xlabel("log-SNR (left = high noise)")
    axes[0].set_ylabel("(balanced acc - chance) / margin  (undecided below 1)")
    axes[0].set_title("E-cls probe per split node (color = depth)")
    if model is not None:
        axes[1].set_xlabel("log-SNR")
        axes[1].set_ylabel("fraction decided (committor)")
        axes[1].set_title("E-com per split node")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig_path = ROOT / "results" / "figures" / f"phase3_split_times_{tag}.png"
    fig.savefig(fig_path, dpi=150)
    print(f"Saved {fig_path}")


if __name__ == "__main__":
    main()
