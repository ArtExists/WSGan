"""Phase 3 final test run for H1: frozen settings, test_unseen classes, several seeds.

Per seed (--seed k): load the denoiser trained on trainval (train.py, test config), generate unseen
features with each frozen method (T-noise / T-real / T-gauss) `eval_repeats` times with different
sampling draws, train the GZSL classifier, evaluate on test_seen / test_unseen.
Writes results/test_<ds>_seed<k>.json and one results.csv row per (method, repeat).

--summary: combine all seeds into the H1 table: mean +- std over seeds (each seed = mean over its
repeats), paired Wilcoxon over seeds for each warm start vs T-noise (one-sided "greater", which is
the H1 direction, and two-sided), and a bootstrap 95% CI over classes for the H difference.
Writes results/phase3_h1_<ds>.json and results/phase3_h1_<ds>.md.

Nothing here selects anything: all settings come from the config, chosen on validation classes.
"""

import argparse
import json
import time

import numpy as np
import torch
from scipy.stats import wilcoxon

from phase3_common import (
    ds_name,
    ROOT, load_cfg, load_denoiser, load_split_and_tree, required_split_nodes, save_json,
    schedule_for, seen_names,
)
from src.diagnostics import log_experiment_result
from src.generate import synthesize_unseen_features
from src.gzsl import compute_per_class_accuracy, evaluate_linear_classifier, train_linear_classifier


def method_key(m: dict) -> str:
    return f"{m['trunk']}_w{m['w']}_N{m['N']}_s{m['s']}"


def run_seed(cfg: dict, seed: int) -> None:
    assert cfg["mode"] == "test" and cfg["train"]["mode"] == "test"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split, tree = load_split_and_tree(cfg)
    schedule = schedule_for(cfg, device)
    x = split.x_seen_train.to(device)
    y = split.y_seen_train.to(device)
    attrs = split.class_attrs.to(device)
    x_te_s = split.x_seen_test.to(device)
    x_te_u = split.x_unseen_test.to(device)
    model = load_denoiser(cfg, seed, x.shape[1], attrs.shape[1], device)
    eps_fn = lambda z, t, c=None: model(z, t, c)
    ecfg = cfg["train"]["eval_t_noise"]
    num_steps = cfg["train"]["diffusion"]["num_steps"]
    tcfg = cfg["test"]
    seen = set(seen_names(split))

    # E-cls split times are model-free (seen trainval features only): estimated once, shared by all seeds.
    ds = ds_name(cfg)
    st = json.load(open(ROOT / "results" / f"split_times_{ds}_test_seed0.json", "r", encoding="utf-8"))
    est = cfg["split_time"].get("estimator", "e_cls")
    split_times = {n: int(r[f"t_{est}"]) for n, r in st["nodes"].items()}
    need = required_split_nodes(split, tree)
    assert set(need) <= set(split_times), "split_times json is missing nodes"

    gauss_cache = {}
    out = {"dataset": cfg["dataset"], "seed": seed, "split_times": split_times, "methods": {}}
    for m in tcfg["methods"]:
        key = method_key(m)
        reps = []
        for r in range(int(tcfg["eval_repeats"])):
            t0 = time.time()
            x_syn, y_syn, info = synthesize_unseen_features(
                split.unseen_classes, split.class_id_to_name, split.class_name_to_id, seen, tree,
                split_times, x, y, attrs, eps_fn, schedule, trunk_type=m["trunk"], n_per_class=int(m["N"]),
                t_scale=float(m["s"]), num_steps=num_steps, guidance_scale=float(m["w"]),
                seed=1000 * seed + 100 + r, gauss_cache=gauss_cache,
            )
            # Same classifier seed for every method within a seed -> paired comparison.
            clf = train_linear_classifier(
                torch.cat([x, x_syn]), torch.cat([y, y_syn]), num_classes=attrs.shape[0],
                epochs=ecfg["clf_epochs"], batch_size=ecfg["clf_batch_size"], lr=ecfg["clf_lr"],
                weight_decay=ecfg["clf_weight_decay"], seed=seed, device=device,
            )
            metrics, per_u = evaluate_linear_classifier(
                clf, x_te_s, split.y_seen_test, x_te_u, split.y_unseen_test,
                split.seen_classes, split.unseen_classes,
            )
            with torch.no_grad():
                pred_s = torch.argmax(clf(x_te_s), dim=1).cpu().numpy()
            per_s = compute_per_class_accuracy(split.y_seen_test, pred_s, split.seen_classes)
            rec = {"repeat": r, "mean_nfe": info["mean_nfe"], **metrics,
                   "per_unseen": {str(k): v for k, v in per_u.items()},
                   "per_seen": {str(k): v for k, v in per_s.items()}}
            reps.append(rec)
            log_experiment_result(
                str(ROOT / "results" / "results.csv"), f"{cfg['experiment_id']}_{key}_rep{r}",
                {**m, "eval_repeats": tcfg["eval_repeats"], "train_config": cfg["train"]},
                cfg["dataset"], seed,
                {"mode": "test", "repeat": r, "mean_nfe": info["mean_nfe"], **metrics},
            )
            print(f"  seed={seed} {key:28s} rep={r}: H={metrics['H']*100:5.2f} U={metrics['U']*100:5.2f} "
                  f"S={metrics['S']*100:5.2f} ZSL={metrics['ZSL']*100:5.2f} NFE={info['mean_nfe']:.0f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)
        out["methods"][key] = {"config": m, "repeats": reps}
        save_json(out, ROOT / "results" / f"test_{ds}_seed{seed}.json")
    print(f"Saved results/test_{ds}_seed{seed}.json", flush=True)


def h_from(u: float, s: float) -> float:
    return 0.0 if u + s == 0 else 2 * u * s / (u + s)


def summarize(cfg: dict) -> None:
    ds = ds_name(cfg)
    runs = []
    for k in cfg["seeds"]:
        p = ROOT / "results" / f"test_{ds}_seed{k}.json"
        if p.exists():
            runs.append(json.load(open(p, "r", encoding="utf-8")))
    assert runs, "no per-seed results found"
    assert cfg["test"]["methods"][0]["trunk"] == "T-noise", "first method must be the T-noise control"
    keys = [method_key(m) for m in cfg["test"]["methods"]]
    h1_table(cfg, runs, keys, title=f"Phase 3 H1 table: {cfg['dataset']}", stem=f"phase3_h1_{ds}")


def paired_table(cfg: dict, runs: list, keys: list, ref: str = None) -> dict:
    """Mean +- std over seeds; for every other key, dH = H(key) - H(ref) per seed, Wilcoxon over seeds
    (one-sided greater and two-sided), 95% class-bootstrap CI of dH. ref defaults to the T-noise key.
    The bootstrap indices depend only on the class counts (rng seed 0), so every ref uses the same resamples."""
    seeds = [r["seed"] for r in runs]
    base = ref if ref is not None else next(k for k in keys if k.startswith("T-noise"))
    assert base in keys, base
    dkey = "dH_vs_" + base.split("_")[0]

    # per seed: mean over repeats of U, S, H, ZSL; per class: mean over seeds and repeats
    per_seed = {k: {mt: [] for mt in ("U", "S", "H", "ZSL")} for k in keys}
    per_cls_u = {k: [] for k in keys}
    per_cls_s = {k: [] for k in keys}
    for run in runs:
        for k in keys:
            reps = run["methods"][k]["repeats"]
            for mt in ("U", "S", "H", "ZSL"):
                per_seed[k][mt].append(float(np.mean([r[mt] for r in reps])))
            ucls = sorted(reps[0]["per_unseen"])
            scls = sorted(reps[0]["per_seen"])
            per_cls_u[k].append(np.mean([[r["per_unseen"][c] for c in ucls] for r in reps], axis=0))
            per_cls_s[k].append(np.mean([[r["per_seen"][c] for c in scls] for r in reps], axis=0))
    cls_u = {k: np.mean(v, axis=0) for k, v in per_cls_u.items()}
    cls_s = {k: np.mean(v, axis=0) for k, v in per_cls_s.items()}

    rng = np.random.default_rng(0)
    n_boot = int(cfg["test"].get("bootstrap", 2000))
    nu, ns = len(cls_u[base]), len(cls_s[base])
    iu = rng.integers(0, nu, size=(n_boot, nu))
    is_ = rng.integers(0, ns, size=(n_boot, ns))

    def boot_h(k):
        u = cls_u[k][iu].mean(axis=1)
        s = cls_s[k][is_].mean(axis=1)
        return np.where(u + s > 0, 2 * u * s / np.maximum(u + s, 1e-12), 0.0)

    hb_base = boot_h(base)
    table = {"dataset": cfg["dataset"], "seeds": seeds, "n_seeds": len(seeds),
             "eval_repeats": cfg["test"]["eval_repeats"], "methods": {}}
    for k in keys:
        row = {"config": runs[0]["methods"][k]["config"]}
        for mt in ("U", "S", "H", "ZSL"):
            v = np.array(per_seed[k][mt]) * 100
            row[mt] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                       "per_seed": v.tolist()}
        hb = boot_h(k) * 100
        row["H_ci95_classes"] = [float(np.percentile(hb, 2.5)), float(np.percentile(hb, 97.5))]
        if k != base:
            d = (np.array(per_seed[k]["H"]) - np.array(per_seed[base]["H"])) * 100
            row[dkey] = {"mean": float(d.mean()), "per_seed": d.tolist()}
            if len(d) >= 2 and np.any(d != 0):
                row["wilcoxon_greater_p"] = float(wilcoxon(d, alternative="greater").pvalue)
                row["wilcoxon_two_sided_p"] = float(wilcoxon(d).pvalue)
            db = (boot_h(k) - hb_base) * 100
            row["dH_ci95_classes"] = [float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))]
            row["n_seeds_better"] = int(np.sum(d > 0))
            row["n_seeds_worse"] = int(np.sum(d < 0))
        table["methods"][k] = row
    table["ref"] = base
    return table


def h1_table(cfg: dict, runs: list, keys: list, title: str, stem: str, ref: str = None) -> None:
    """paired_table vs ref (default T-noise); writes results/<stem>.md/.json and a results.csv summary row."""
    seeds = [r["seed"] for r in runs]
    table = paired_table(cfg, runs, keys, ref)
    base = table["ref"]
    dkey = "dH_vs_" + base.split("_")[0]
    save_json(table, ROOT / "results" / f"{stem}.json")

    lines = [f"# {title} (test split, {len(seeds)} seeds, "
             f"{cfg['test']['eval_repeats']} sampling draws per seed)", "",
             f"| method | U | S | H | ZSL | dH vs {base.split('_')[0]} | seeds better | Wilcoxon p (greater / two-sided) | dH 95% CI (classes) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for k in keys:
        r = table["methods"][k]
        f = lambda mt: f"{r[mt]['mean']:.2f} ± {r[mt]['std']:.2f}"
        if k == base:
            extra = "— | — | — | —"
        else:
            p1 = r.get("wilcoxon_greater_p")
            p2 = r.get("wilcoxon_two_sided_p")
            ps = "n/a" if p1 is None else f"{p1:.3f} / {p2:.3f}"
            extra = (f"{r[dkey]['mean']:+.2f} | {r['n_seeds_better']}/{len(seeds)} | {ps} | "
                     f"[{r['dH_ci95_classes'][0]:+.2f}, {r['dH_ci95_classes'][1]:+.2f}]")
        lines.append(f"| {k} | {f('U')} | {f('S')} | {f('H')} | {f('ZSL')} | {extra} |")
    lines += ["", "Mean ± std over seeds (each seed averaged over its sampling draws). With 5 seeds the "
              "smallest possible Wilcoxon p is 0.031 one-sided and 0.062 two-sided.",
              "Bootstrap CI resamples seen and unseen classes (per-class accuracy averaged over seeds and draws)."]
    md = "\n".join(lines) + "\n"
    (ROOT / "results" / f"{stem}.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    log_experiment_result(str(ROOT / "results" / "results.csv"), f"{stem}_summary",
                          cfg["test"], cfg["dataset"], -1,
                          {k: table["methods"][k]["H"]["mean"] for k in keys})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/cub_test_phase3.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    if args.summary:
        summarize(cfg)
    else:
        run_seed(cfg, args.seed if args.seed is not None else 0)


if __name__ == "__main__":
    main()
