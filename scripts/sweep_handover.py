"""Phase 3: handover sweep on the validation split (H1/H2 tuning, never on test classes).

Stage 1: T-noise over (w, N); T-real / T-gauss over (s, w, N) with t_h = t_a scaled by s on log-SNR.
Stage 2: absolute-t grid (same t_h for every unseen class) at each trunk's stage-1 best (w, N),
         for the H-versus-handover-time curve (H2).
Every evaluation is appended to results/results.csv; a JSON summary and figure are written too.
"""

import argparse
import json
import time
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from phase3_common import (
    ROOT, load_cfg, load_denoiser, load_split_and_tree, required_split_nodes, save_json,
    schedule_for, seen_names, train_seen_classifier,
)
from src.diagnostics import log_experiment_result
from src.generate import synthesize_unseen_features
from src.gzsl import evaluate_linear_classifier, train_linear_classifier


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/cub_val_phase3.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--estimator", default="e_cls", choices=["e_cls", "e_com"])
    ap.add_argument("--stage", default="all", choices=["1", "2", "all"])
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    assert cfg["mode"] == "val", "The handover sweep is a tuning step: validation classes only."
    sw = cfg["sweep"]
    seed = args.seed
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split, tree = load_split_and_tree(cfg)
    schedule = schedule_for(cfg, device)
    x = split.x_seen_train.to(device)
    y = split.y_seen_train.to(device)
    attrs = split.class_attrs.to(device)
    model = load_denoiser(cfg, seed, x.shape[1], attrs.shape[1], device)
    eps_fn = lambda z, t, c=None: model(z, t, c)
    ecfg = cfg["train"]["eval_t_noise"]
    num_steps = cfg["train"]["diffusion"]["num_steps"]

    tag = f"{cfg['dataset'].lower()}_{cfg['mode']}_seed{seed}"
    with open(ROOT / "results" / f"split_times_{tag}.json", "r", encoding="utf-8") as f:
        st = json.load(f)
    split_times = {n: int(r[f"t_{args.estimator}"]) for n, r in st["nodes"].items()}
    need = required_split_nodes(split, tree)
    assert set(need) <= set(split_times), "split_times json is missing nodes; rerun split_times.py"

    # Seen-only classifier for the ancestor-capture diagnostic
    seen_clf = train_seen_classifier(split, x, y, cfg, seed)
    seen_arr = torch.tensor(split.seen_classes, device=device)
    seen = set(seen_names(split))
    anc_seen_ids = {}
    for u in split.unseen_classes:
        anc, _ = tree.deepest_seen_ancestor(split.class_id_to_name[u], seen)
        anc_seen_ids[u] = {split.class_name_to_id[n] for n in tree.seen_descendants(anc, seen)}

    gauss_cache = {}  # ancestor -> (mu, cov, evals, evecs); x_seen is fixed for the whole sweep
    out_path = ROOT / "results" / f"sweep_{tag}_{args.estimator}.json"
    records = []
    if out_path.exists() and args.stage == "2":
        records = json.load(open(out_path, "r", encoding="utf-8"))["records"]

    def run(trunk: str, w: float, n_gen: int, s: float = 1.0, t_abs=None) -> dict:
        t0 = time.time()
        x_syn, y_syn, info = synthesize_unseen_features(
            split.unseen_classes, split.class_id_to_name, split.class_name_to_id, seen, tree,
            split_times, x, y, attrs, eps_fn, schedule, trunk_type=trunk, n_per_class=n_gen,
            t_override=t_abs, t_scale=s, num_steps=num_steps, guidance_scale=w, seed=seed + 100,
            gauss_cache=gauss_cache,
        )
        with torch.no_grad():
            pred = seen_arr[torch.argmax(seen_clf(x_syn)[:, seen_arr], dim=1)].cpu().numpy()
        y_np = y_syn.cpu().numpy()
        anc_cap = float(np.mean([p in anc_seen_ids[int(t)] for p, t in zip(pred, y_np)]))

        clf = train_linear_classifier(
            torch.cat([x, x_syn]), torch.cat([y, y_syn]), num_classes=attrs.shape[0],
            epochs=ecfg["clf_epochs"], batch_size=ecfg["clf_batch_size"], lr=ecfg["clf_lr"],
            weight_decay=ecfg["clf_weight_decay"], seed=seed, device=device,
        )
        metrics, per_u = evaluate_linear_classifier(
            clf, split.x_seen_test.to(device), split.y_seen_test, split.x_unseen_test.to(device),
            split.y_unseen_test, split.seen_classes, split.unseen_classes,
        )
        rec = {"trunk": trunk, "w": w, "N": n_gen, "s": s, "t_abs": t_abs, "estimator": args.estimator,
               "mean_nfe": info["mean_nfe"], "ancestor_capture": anc_cap, **metrics,
               "per_unseen": {str(k): v for k, v in per_u.items()}}
        exp = (f"phase3_sweep_{tag}_{trunk}_w{w}_N{n_gen}"
               + (f"_tabs{t_abs}" if t_abs is not None else f"_s{s}") + f"_{args.estimator}")
        log_experiment_result(str(ROOT / "results" / "results.csv"), exp,
                              {**cfg["sweep"], "trunk": trunk, "w": w, "N": n_gen, "s": s, "t_abs": t_abs,
                               "estimator": args.estimator, "train_config": cfg["train"]},
                              cfg["dataset"], seed, {k: v for k, v in rec.items() if k != "per_unseen"})
        where = f"t={t_abs}" if t_abs is not None else f"s={s}"
        print(f"  {trunk:8s} w={w} N={n_gen:4d} {where:8s}: H={metrics['H']*100:5.2f} "
              f"U={metrics['U']*100:5.2f} S={metrics['S']*100:5.2f} ZSL={metrics['ZSL']*100:5.2f} "
              f"anc_cap={anc_cap:.2f} NFE={info['mean_nfe']:.0f} [{time.time()-t0:.0f}s]", flush=True)
        records.append(rec)
        save_json({"config": cfg["sweep"], "split_times": split_times, "records": records}, out_path)
        return rec

    if args.stage in ("1", "all"):
        print("Stage 1: T-noise grid", flush=True)
        for w in sw["guidance_scales"]:
            for n_gen in sw["n_per_class"]:
                run("T-noise", w, n_gen)
        for trunk in sw["trunks"]:
            print(f"Stage 1: {trunk} grid over s", flush=True)
            for s in sw["t_scales"]:
                for w in sw["guidance_scales"]:
                    for n_gen in sw["n_per_class"]:
                        run(trunk, w, n_gen, s=s)

    def best(trunk: str, absolute: bool = False) -> dict:
        rs = [r for r in records if r["trunk"] == trunk and ((r["t_abs"] is not None) == absolute)]
        return max(rs, key=lambda r: r["H"])

    if args.stage in ("2", "all"):
        for trunk in sw["trunks"]:
            b = best(trunk)
            print(f"Stage 2: {trunk} absolute-t grid at w={b['w']}, N={b['N']}", flush=True)
            for t_abs in sw["t_abs_grid"]:
                run(trunk, b["w"], b["N"], t_abs=int(t_abs))

    # Summary + H2 figure
    bn = best("T-noise")
    print(f"\nBest T-noise: H={bn['H']*100:.2f} (w={bn['w']}, N={bn['N']})")
    for trunk in sw["trunks"]:
        b = best(trunk)
        print(f"Best {trunk} (relative s): H={b['H']*100:.2f} (s={b['s']}, w={b['w']}, N={b['N']}) "
              f"gain over T-noise {100*(b['H']-bn['H']):+.2f}")

    abs_recs = [r for r in records if r["t_abs"] is not None]
    if abs_recs:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for trunk in sw["trunks"]:
            rs = sorted([r for r in abs_recs if r["trunk"] == trunk], key=lambda r: r["t_abs"])
            if not rs:
                continue
            lam = [schedule.log_snr(r["t_abs"]) for r in rs]
            axes[0].plot(lam, [100 * r["H"] for r in rs], "o-", label=f"{trunk} (w={rs[0]['w']}, N={rs[0]['N']})")
            axes[1].plot(lam, [r["ancestor_capture"] for r in rs], "o-", label=trunk)
        axes[0].axhline(100 * bn["H"], c="gray", ls="--", label=f"T-noise best ({100*bn['H']:.1f})")
        node_lams = []
        for node, users in need.items():
            node_lams += [schedule.log_snr(split_times[node])] * len(users)
        for ax in axes:
            for q, ls in zip(np.percentile(node_lams, [25, 50, 75]), [":", "-", ":"]):
                ax.axvline(q, c="r", ls=ls, lw=1)
            ax.set_xlabel("handover log-SNR (left = more noise); red = t_a quartiles over unseen classes")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        axes[0].set_ylabel("validation GZSL H (%)")
        axes[1].set_ylabel("ancestor capture (seen-only clf)")
        axes[0].set_title(f"{cfg['dataset']} val: H vs absolute handover time (H2)")
        fig.tight_layout()
        fig_path = ROOT / "results" / "figures" / f"phase3_h2_{tag}_{args.estimator}.png"
        fig.savefig(fig_path, dpi=150)
        print(f"Saved {fig_path}")


if __name__ == "__main__":
    main()
