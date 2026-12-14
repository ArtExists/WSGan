"""Phase 4 GPU work: alpha-mix baseline, T-real-sim ablation, leakage / diversity diagnostics (H4).

--alpha-val      (validation classes only) tune the alpha-mix weight on the val checkpoint at the frozen
                 validation T-noise setting; writes results/phase4_alpha_<ds>_val.json.
--seed k         (test) with the frozen test settings and the Phase 3 test checkpoint of seed k:
                 * T-real-sim (same s, w, N as T-real) and alpha-mix (alpha from --alpha-val), 3 sampling
                   draws each, same classifier seed as Phase 3 -> results/test4_<ds>_seed<k>.json
                 * H4 diagnostics on an absolute handover grid and at the frozen settings: sibling capture
                   (share of samples a seen-only classifier assigns to the seen class the trunk started
                   from), ancestor capture, and diversity (trace of synthetic covariance / trace of real
                   unseen covariance, analysis only) -> results/phase4_h4_<ds>_seed<k>.json
--summary        Table 2 rows (T-noise base and the Phase 3 trunks, plus T-real-sim and alpha-mix) with the
                 same statistics as the H1 table -> results/phase4_table2_<ds>.md/json; H4 figure.

alpha-mix (HGAN-style, inside our generator): x = (1 - alpha) * x_child + alpha * x_parent, where x_child is
the T-noise sample for unseen class u and x_parent is a T-noise sample conditioned on the mean attribute
vector of the seen descendants of u's deepest seen ancestor.
"""

import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from phase3_common import (
    ds_name,
    ROOT, load_cfg, load_denoiser, load_split_and_tree, required_split_nodes, save_json,
    schedule_for, seen_names, train_seen_classifier,
)
from src.diagnostics import log_experiment_result
from src.diffusion import ddim_sample
from src.generate import synthesize_unseen_features
from src.gzsl import compute_per_class_accuracy, evaluate_linear_classifier, train_linear_classifier
from src.trunks import fit_gauss_trunk_params, sample_trunk_gauss, sample_trunk_real, sample_trunk_real_sim

H4_T_GRID = [500, 700, 800, 850, 900, 950, 980]
H4_N = 200


class Ctx:
    def __init__(self, cfg: dict, seed: int, need_split_times: bool = True):
        self.cfg, self.seed = cfg, seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.split, self.tree = load_split_and_tree(cfg)
        sp = self.split
        self.schedule = schedule_for(cfg, self.device)
        self.x = sp.x_seen_train.to(self.device)
        self.y = sp.y_seen_train.to(self.device)
        self.attrs = sp.class_attrs.to(self.device)
        self.x_te_s = sp.x_seen_test.to(self.device)
        self.x_te_u = sp.x_unseen_test.to(self.device)
        self.model = load_denoiser(cfg, seed, self.x.shape[1], self.attrs.shape[1], self.device)
        self.eps_fn = lambda z, t, c=None: self.model(z, t, c)
        self.ecfg = cfg["train"]["eval_t_noise"]
        self.num_steps = cfg["train"]["diffusion"]["num_steps"]
        self.seen = set(seen_names(sp))
        self.anc = {u: self.tree.deepest_seen_ancestor(sp.class_id_to_name[u], self.seen) for u in sp.unseen_classes}
        self.gauss_cache = {}
        self.split_times = None
        if need_split_times:
            ds = ds_name(cfg)
            st = json.load(open(ROOT / "results" / f"split_times_{ds}_{cfg['mode']}_seed0.json", encoding="utf-8"))
            self.split_times = {n: int(r["t_e_cls"]) for n, r in st["nodes"].items()}
            assert set(required_split_nodes(sp, self.tree)) <= set(self.split_times)
        # parent attribute per unseen class: mean attribute of the ancestor's seen descendants
        self.attrs_parent = self.attrs.clone()
        for u, (a, _) in self.anc.items():
            ids = [sp.class_name_to_id[n] for n in self.tree.seen_descendants(a, self.seen)]
            self.attrs_parent[u] = self.attrs[ids].mean(dim=0)

    def synth(self, trunk: str, w: float, n: int, s: float, sample_seed: int, attrs=None, t_abs=None):
        sp = self.split
        return synthesize_unseen_features(
            sp.unseen_classes, sp.class_id_to_name, sp.class_name_to_id, self.seen, self.tree,
            self.split_times if self.split_times is not None else {}, self.x, self.y,
            self.attrs if attrs is None else attrs, self.eps_fn, self.schedule, trunk_type=trunk,
            n_per_class=n, t_override=t_abs, t_scale=s, num_steps=self.num_steps, guidance_scale=w,
            seed=sample_seed, gauss_cache=self.gauss_cache,
        )

    def alpha_mix(self, alpha: float, w: float, n: int, sample_seed: int):
        xc, yc, info = self.synth("T-noise", w, n, 1.0, sample_seed)
        xp, yp, _ = self.synth("T-noise", w, n, 1.0, sample_seed + 50000, attrs=self.attrs_parent)
        assert torch.equal(yc, yp)
        return (1.0 - alpha) * xc + alpha * xp, yc, {"mean_nfe": 2 * info["mean_nfe"]}

    def evaluate(self, x_syn, y_syn):
        sp = self.split
        clf = train_linear_classifier(
            torch.cat([self.x, x_syn]), torch.cat([self.y, y_syn]), num_classes=self.attrs.shape[0],
            epochs=self.ecfg["clf_epochs"], batch_size=self.ecfg["clf_batch_size"], lr=self.ecfg["clf_lr"],
            weight_decay=self.ecfg["clf_weight_decay"], seed=self.seed, device=self.device,
        )
        metrics, per_u = evaluate_linear_classifier(
            clf, self.x_te_s, sp.y_seen_test, self.x_te_u, sp.y_unseen_test, sp.seen_classes, sp.unseen_classes)
        with torch.no_grad():
            pred_s = torch.argmax(clf(self.x_te_s), dim=1).cpu().numpy()
        per_s = compute_per_class_accuracy(sp.y_seen_test, pred_s, sp.seen_classes)
        return metrics, per_u, per_s


def method_key(m: dict) -> str:
    if m["trunk"] == "alpha-mix":
        return f"alpha-mix_w{m['w']}_N{m['N']}_a{m['alpha']}"
    return f"{m['trunk']}_w{m['w']}_N{m['N']}_s{m['s']}"


# --------------------------------------------------------------------------------------------- alpha (val)
def alpha_val(val_cfg_path: str, test_cfg: dict) -> None:
    cfg = load_cfg(val_cfg_path)
    assert cfg["mode"] == "val", "alpha is tuned on validation classes only"
    p4 = test_cfg["phase4"]
    w, n = p4["alpha_w"], p4["alpha_N"]
    ctx = Ctx(cfg, 0)  # split times are only looked up, not used, for T-noise generation
    res = {}
    for a in p4["alpha_grid"]:
        hs = []
        for r in range(int(test_cfg["test"]["eval_repeats"])):
            t0 = time.time()
            if a == 0:
                x_syn, y_syn, _ = ctx.synth("T-noise", w, n, 1.0, 100 + r)
            else:
                x_syn, y_syn, _ = ctx.alpha_mix(a, w, n, 100 + r)
            m, _, _ = ctx.evaluate(x_syn, y_syn)
            hs.append(m["H"])
            log_experiment_result(str(ROOT / "results" / "results.csv"),
                                  f"phase4_alpha_{cfg['dataset'].lower()}_val_a{a}_rep{r}",
                                  {"alpha": a, "w": w, "N": n}, cfg["dataset"], 0, {"mode": "val", **m})
            print(f"  val alpha={a}: rep={r} H={m['H']*100:.2f} U={m['U']*100:.2f} S={m['S']*100:.2f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)
        res[str(a)] = float(np.mean(hs))
    best = max((a for a in p4["alpha_grid"] if a > 0), key=lambda a: res[str(a)])
    out = {"dataset": cfg["dataset"], "w": w, "N": n, "val_H_by_alpha": res, "alpha": best}
    save_json(out, ROOT / "results" / f"phase4_alpha_{cfg['dataset'].lower()}_val.json")
    print(f"alpha chosen on validation: {best} (val H by alpha: "
          + ", ".join(f"{k}: {v*100:.2f}" for k, v in res.items()) + ")", flush=True)


# --------------------------------------------------------------------------------------------- test seed
def h4_diagnostics(ctx: Ctx, w: float, frozen: dict) -> dict:
    sp, sched, dev = ctx.split, ctx.schedule, ctx.device
    seen_clf = train_seen_classifier(sp, ctx.x, ctx.y, ctx.cfg, ctx.seed)
    seen_arr = torch.tensor(sp.seen_classes, device=dev)
    y_u = torch.as_tensor(sp.y_unseen_test, device=dev)
    real_tr = {u: float(torch.var(ctx.x_te_u[y_u == u], dim=0).sum()) for u in sp.unseen_classes}
    anc_ids = {u: {sp.class_name_to_id[n] for n in ctx.tree.seen_descendants(a, ctx.seen)} for u, (a, _) in ctx.anc.items()}

    @torch.no_grad()
    def one(trunk: str, t_h_of, tag):
        gen = torch.Generator(device=dev).manual_seed(1000 * ctx.seed + 7)
        per = {}
        for ui, u in enumerate(sp.unseen_classes):
            a, depth = ctx.anc[u]
            ids = torch.tensor(sorted(anc_ids[u]), device=dev)
            mask = torch.isin(ctx.y, ids)
            xa, ya = ctx.x[mask], ctx.y[mask]
            if trunk == "T-noise":
                t_h, src = sched.T, None
                xs = torch.randn((H4_N, ctx.x.shape[1]), generator=gen, device=dev)
            else:
                node = ctx.tree.nearest_splitting_ancestor(a, ctx.seen)
                t_h = t_h_of(ctx.split_times[node])
                if trunk == "T-real":
                    xs, src = sample_trunk_real(xa, ya, H4_N, t_h, sched, generator=gen)
                elif trunk == "T-real-sim":
                    xs, src = sample_trunk_real_sim(xa, ya, ctx.attrs, ctx.attrs[u], H4_N, t_h, sched, generator=gen)
                else:
                    if a not in ctx.gauss_cache:
                        ctx.gauss_cache[a] = fit_gauss_trunk_params(xa)
                    xs = sample_trunk_gauss(xa, H4_N, t_h, sched, cached_params=ctx.gauss_cache[a], seed=1000 * ctx.seed + ui)
                    src = None
            cond = ctx.attrs[u].unsqueeze(0).expand(H4_N, -1)
            xg = ddim_sample(ctx.eps_fn, sched, xs, t_h, num_steps=ctx.num_steps, eta=0.0, cond=cond, guidance_scale=w)
            pred = seen_arr[torch.argmax(seen_clf(xg)[:, seen_arr], dim=1)]
            rec = {"depth": int(depth), "t_h": int(t_h),
                   "ancestor_capture": float(torch.isin(pred, torch.tensor(sorted(anc_ids[u]), device=dev)).float().mean()),
                   "diversity": float(torch.var(xg, dim=0).sum()) / real_tr[u]}
            if src is not None:
                rec["sibling_capture"] = float((pred == src).float().mean())
            per[str(u)] = rec
        agg = {k: float(np.mean([r[k] for r in per.values()])) for k in ("ancestor_capture", "diversity")}
        if any("sibling_capture" in r for r in per.values()):
            agg["sibling_capture"] = float(np.mean([r["sibling_capture"] for r in per.values()]))
        print(f"  H4 {trunk:10s} {tag:>8s}: sib={agg.get('sibling_capture', float('nan')):.3f} "
              f"anc={agg['ancestor_capture']:.3f} div={agg['diversity']:.3f}", flush=True)
        return {"trunk": trunk, "tag": tag, **agg, "per_class": per}

    recs = [one("T-noise", None, "T")]
    for trunk in ("T-real", "T-real-sim", "T-gauss"):
        for t in H4_T_GRID:
            recs.append(one(trunk, lambda ta, t=t: int(t), f"t={t}"))
        s = frozen[trunk]
        recs.append(one(trunk, lambda ta, s=s: ctx.schedule.scale_t_by_log_snr(ta, s) if abs(s - 1) > 1e-8 else int(ta),
                        f"s={s}"))
    return {"N": H4_N, "w": w, "t_grid": H4_T_GRID, "records": recs}


def run_seed(cfg: dict, seed: int, alpha_only: bool = False) -> None:
    assert cfg["mode"] == "test"
    ds = ds_name(cfg)
    ctx = Ctx(cfg, seed)
    # alpha stays frozen from the Phase 4 res101 validation tuning (Phase 6 does not re-tune)
    alpha = json.load(open(ROOT / "results" / f"phase4_alpha_{cfg['dataset'].lower()}_val.json", encoding="utf-8"))["alpha"]
    base_methods = {m["trunk"]: m for m in cfg["test"]["methods"]}
    tr = base_methods["T-real"]
    methods = [{"trunk": "T-real-sim", "w": tr["w"], "N": tr["N"], "s": tr["s"]},
               {"trunk": "alpha-mix", "w": base_methods["T-noise"]["w"], "N": base_methods["T-noise"]["N"],
                "s": 1.0, "alpha": alpha}]
    out = {"dataset": cfg["dataset"], "seed": seed, "methods": {}}
    p_out = ROOT / "results" / f"test4_{ds}_seed{seed}.json"
    if alpha_only:
        # re-tuned alpha: keep the other Phase 4 rows, replace the alpha-mix row
        out = json.load(open(p_out, encoding="utf-8"))
        out["methods"] = {k: v for k, v in out["methods"].items() if not k.startswith("alpha-mix")}
        methods = [m for m in methods if m["trunk"] == "alpha-mix"]
    for m in methods:
        key, reps = method_key(m), []
        for r in range(int(cfg["test"]["eval_repeats"])):
            t0 = time.time()
            sd = 1000 * seed + 100 + r  # same sampling seeds as the Phase 3 test run
            if m["trunk"] == "alpha-mix":
                x_syn, y_syn, info = ctx.alpha_mix(m["alpha"], m["w"], m["N"], sd)
            else:
                x_syn, y_syn, info = ctx.synth(m["trunk"], m["w"], m["N"], m["s"], sd)
            metrics, per_u, per_s = ctx.evaluate(x_syn, y_syn)
            reps.append({"repeat": r, "mean_nfe": info["mean_nfe"], **metrics,
                         "per_unseen": {str(k): v for k, v in per_u.items()},
                         "per_seen": {str(k): v for k, v in per_s.items()}})
            log_experiment_result(str(ROOT / "results" / "results.csv"), f"phase4_{ds}_test_{key}_rep{r}",
                                  {**m, "train_config": cfg["train"]}, cfg["dataset"], seed,
                                  {"mode": "test", "repeat": r, "mean_nfe": info["mean_nfe"], **metrics})
            print(f"  seed={seed} {key:30s} rep={r}: H={metrics['H']*100:5.2f} U={metrics['U']*100:5.2f} "
                  f"S={metrics['S']*100:5.2f} ZSL={metrics['ZSL']*100:5.2f} NFE={info['mean_nfe']:.0f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)
        out["methods"][key] = {"config": m, "repeats": reps}
        save_json(out, ROOT / "results" / f"test4_{ds}_seed{seed}.json")
    if alpha_only:
        print(f"Saved test4_{ds}_seed{seed}.json (alpha-mix row only)", flush=True)
        return
    frozen = {"T-real": tr["s"], "T-real-sim": tr["s"], "T-gauss": base_methods["T-gauss"]["s"]}
    h4 = h4_diagnostics(ctx, float(tr["w"]), frozen)
    save_json({"dataset": cfg["dataset"], "seed": seed, **h4}, ROOT / "results" / f"phase4_h4_{ds}_seed{seed}.json")
    print(f"Saved test4_{ds}_seed{seed}.json and phase4_h4_{ds}_seed{seed}.json", flush=True)


# --------------------------------------------------------------------------------------------- summary
def summarize(cfg: dict) -> None:
    from test_phase3 import h1_table  # same statistics as the Phase 3 H1 table
    ds = ds_name(cfg)
    runs = []
    for k in cfg["seeds"]:
        p3, p4 = ROOT / "results" / f"test_{ds}_seed{k}.json", ROOT / "results" / f"test4_{ds}_seed{k}.json"
        if p3.exists() and p4.exists():
            r = json.load(open(p3, encoding="utf-8"))
            r["methods"].update(json.load(open(p4, encoding="utf-8"))["methods"])
            r["seed"] = k
            runs.append(r)
    assert runs, "no seeds with both Phase 3 and Phase 4 results"
    keys = list(runs[0]["methods"])
    h1_table(cfg, runs, keys, title=f"Phase 4 Table 2 rows: {cfg['dataset']}",
             stem=f"phase4_table2_{ds}")

    # H4 figure for this dataset
    h4 = [json.load(open(p, encoding="utf-8")) for p in sorted((ROOT / "results").glob(f"phase4_h4_{ds}_seed*.json"))]
    if not h4:
        return
    sched = schedule_for(cfg, torch.device("cpu"))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    ref = {k: np.mean([[r for r in h["records"] if r["trunk"] == "T-noise"][0][k] for h in h4])
           for k in ("ancestor_capture", "diversity")}
    for trunk in ("T-real", "T-real-sim", "T-gauss"):
        ts = h4[0]["t_grid"]
        lam = [sched.log_snr(t) for t in ts]
        for ax, k in zip(axes, ("sibling_capture", "ancestor_capture", "diversity")):
            vals = []
            for t in ts:
                v = [next(r for r in h["records"] if r["trunk"] == trunk and r["tag"] == f"t={t}").get(k) for h in h4]
                vals.append(np.nan if v[0] is None else (np.mean(v), np.std(v)))
            if all(isinstance(v, tuple) for v in vals):
                m_, s_ = np.array([v[0] for v in vals]), np.array([v[1] for v in vals])
                ax.plot(lam, m_, "o-", label=trunk)
                ax.fill_between(lam, m_ - s_, m_ + s_, alpha=0.2)
    for ax, k in zip(axes[1:], ("ancestor_capture", "diversity")):
        ax.axhline(ref[k], c="gray", ls="--", label="T-noise")
    for ax, ttl in zip(axes, ("sibling capture (source seen class)", "ancestor capture", "diversity (synthetic / real unseen)")):
        ax.set_title(f"{cfg['dataset']} test: {ttl}")
        ax.set_xlabel("handover log-SNR (left = more noise)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fp = ROOT / "results" / "figures" / f"phase4_h4_{ds}.png"
    fig.savefig(fp, dpi=150)
    print(f"Saved {fp}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/cub_test_phase3.yaml")
    ap.add_argument("--alpha-val", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--alpha-only", action="store_true", help="with --seed: rerun only the alpha-mix row")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    if args.alpha_val:
        alpha_val(cfg["phase4"]["val_config"], cfg)
    elif args.summary:
        summarize(cfg)
    else:
        run_seed(cfg, 0 if args.seed is None else args.seed, alpha_only=args.alpha_only)


if __name__ == "__main__":
    main()
