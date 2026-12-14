"""Phase 7: three sampling-only controls (pre-registration: results/phase7_controls_prereg.md).

--fixed-t-val   (validation classes only) C3 selection of one absolute handover t* for T-real on the validation
                checkpoint (seed 0) with the frozen TEST w and N, grid PHASE7_T_GRID, 3 draws (seeds 100-102).
                The per-node T-real (frozen s) is evaluated on the same draws for reference only.
                -> results/phase7_fixed_t_<ds>_val.json, results.csv rows phase7_<ds>_val_*
                   (--config is the phase3 TEST config; its phase4.val_config names the validation config)
--seed k        (test, --config configs/<ds>_test_phase7.yaml) T-noise and T-real reruns, T-rand-out (C1),
                T-noise-th (C2), T-real-fixed at t* (C3); 3 draws, sampling seeds 1000k+100+r, classifier seed k.
                -> results/test7_<ds>_seed<k>.json, results/phase7_h4_<ds>_seed<k>.json, results.csv rows
                   phase7_<ds>_test_<key>_rep<r>
--summary       (CPU) tables and statistics -> results/phase7_controls_<ds>.md/json
"""

import argparse
import json
import statistics
import time

import numpy as np
import torch

from phase3_common import ROOT, ds_name, load_cfg, save_json, train_seen_classifier
from phase4_gpu import H4_N, Ctx
from src.diagnostics import log_experiment_result
from src.diffusion import ddim_sample
from src.trunks import sample_trunk_real

PHASE7_T_GRID = [900, 920, 940, 950, 960, 970, 980, 990, 995]  # amendment 1 added 995 (prereg)
TIE_H = 0.0010  # 0.10 H percentage points, as a fraction
SAME_SCHEDULE = ("T-real", "T-rand-out", "T-noise-th")


def key_of(m: dict) -> str:
    if m["trunk"] == "T-real-fixed":
        return f"T-real-fixed_w{m['w']}_N{m['N']}_t{m['t']}"
    return f"{m['trunk']}_w{m['w']}_N{m['N']}_s{m['s']}"


def gen(ctx: Ctx, m: dict, sd: int):
    if m["trunk"] == "T-real-fixed":
        return ctx.synth("T-real", m["w"], m["N"], 1.0, sd, t_abs=int(m["t"]))
    return ctx.synth(m["trunk"], m["w"], m["N"], m["s"], sd)


def per_class_t_a(ctx: Ctx) -> list:
    sp, tree = ctx.split, ctx.tree
    return [ctx.split_times[tree.nearest_splitting_ancestor(ctx.anc[u][0], ctx.seen)] for u in sp.unseen_classes]


def select_t_star(mean_h: dict, median_t_a: float) -> tuple:
    """Pre-registered rule: argmax mean H; among points within TIE_H of the best, closest to the median
    per-class E-cls split time; a remaining tie goes to the later t."""
    best = max(mean_h.values())
    cands = [t for t, h in mean_h.items() if best - h <= TIE_H]
    t_star = min(cands, key=lambda t: (abs(t - median_t_a), -t))
    return t_star, cands


# --------------------------------------------------------------------------------------------- validation
def fixed_t_val(test_cfg: dict) -> None:
    cfg = load_cfg(test_cfg["phase4"]["val_config"])
    assert cfg["mode"] == "val", "t* is chosen on validation classes only"
    tr = next(m for m in test_cfg["test"]["methods"] if m["trunk"] == "T-real")
    w, n, s = tr["w"], tr["N"], tr["s"]
    ds = ds_name(cfg)
    ctx = Ctx(cfg, 0)
    med = float(statistics.median(per_class_t_a(ctx)))
    reps = int(test_cfg["test"]["eval_repeats"])
    csv = str(ROOT / "results" / "results.csv")
    out = {"dataset": cfg["dataset"], "mode": "val", "checkpoint_seed": 0, "w": w, "N": n, "T-real_s": s,
           "grid": PHASE7_T_GRID, "tie_H": TIE_H, "median_t_a_e_cls_val": med, "fixed": {}, "per_node": {}}

    def run(m, tag):
        draws = []
        for r in range(reps):
            t0 = time.time()
            x_syn, y_syn, info = gen(ctx, m, 100 + r)
            met, _, _ = ctx.evaluate(x_syn, y_syn)
            draws.append({"repeat": r, "mean_nfe": info["mean_nfe"], **met,
                          "t_h": [p["t_h"] for p in info["per_class"]]})
            log_experiment_result(csv, f"phase7_{ds}_val_{tag}_rep{r}", m, cfg["dataset"], 0,
                                  {"mode": "val", "repeat": r, "mean_nfe": info["mean_nfe"], **met})
            print(f"  val {tag:16s} rep={r}: H={met['H']*100:5.2f} U={met['U']*100:5.2f} S={met['S']*100:5.2f} "
                  f"NFE={info['mean_nfe']:.0f} [{time.time()-t0:.0f}s]", flush=True)
        return {"mean_H": float(np.mean([d["H"] for d in draws])), "draws": draws}

    for t in PHASE7_T_GRID:
        out["fixed"][str(t)] = run({"trunk": "T-real-fixed", "w": w, "N": n, "t": t}, f"fixed_t{t}")
        save_json(out, ROOT / "results" / f"phase7_fixed_t_{ds}_val.json")
    out["per_node"] = run({"trunk": "T-real", "w": w, "N": n, "s": s}, f"pernode_s{s}")
    t_star, cands = select_t_star({t: out["fixed"][str(t)]["mean_H"] for t in PHASE7_T_GRID}, med)
    out.update({"t_star": int(t_star), "tie_candidates": cands})
    save_json(out, ROOT / "results" / f"phase7_fixed_t_{ds}_val.json")
    print(f"t* = {t_star} (candidates within 0.10 H: {cands}; median val t_a {med}); val mean H by t: "
          + ", ".join(f"{t}: {out['fixed'][str(t)]['mean_H']*100:.2f}" for t in PHASE7_T_GRID)
          + f"; per-node T-real s={s}: {out['per_node']['mean_H']*100:.2f}", flush=True)


# --------------------------------------------------------------------------------------------- test seed
def methods_for(cfg: dict) -> list:
    base = {m["trunk"]: m for m in cfg["test"]["methods"]}
    tn, tr = base["T-noise"], base["T-real"]
    t_star = int(cfg["phase7"]["fixed_t"])
    return [dict(tn), dict(tr),
            {"trunk": "T-rand-out", "w": tr["w"], "N": tr["N"], "s": tr["s"]},
            {"trunk": "T-noise-th", "w": tr["w"], "N": tr["N"], "s": tr["s"]},
            {"trunk": "T-real-fixed", "w": tr["w"], "N": tr["N"], "t": t_star}]


def rand_out_diagnostics(ctx: Ctx, w: float, s: float) -> dict:
    """Phase 4 H4 definitions (N = H4_N) at the frozen T-real handover, for T-real and T-rand-out."""
    sp, sched, dev = ctx.split, ctx.schedule, ctx.device
    seen_clf = train_seen_classifier(sp, ctx.x, ctx.y, ctx.cfg, ctx.seed)
    seen_arr = torch.tensor(sp.seen_classes, device=dev)
    y_u = torch.as_tensor(sp.y_unseen_test, device=dev)
    real_tr = {u: float(torch.var(ctx.x_te_u[y_u == u], dim=0).sum()) for u in sp.unseen_classes}
    recs = []
    torch.set_grad_enabled(False)  # sampling only below; the seen classifier above needs gradients
    for trunk in ("T-real", "T-rand-out"):
        g = torch.Generator(device=dev).manual_seed(1000 * ctx.seed + 7)
        per = {}
        for u in sp.unseen_classes:
            a, depth = ctx.anc[u]
            ids = torch.tensor(sorted(ctx.split.class_name_to_id[n] for n in ctx.tree.seen_descendants(a, ctx.seen)),
                               device=dev)
            inside = torch.isin(ctx.y, ids)
            pool = inside if (trunk == "T-real" or not bool((~inside).any())) else ~inside
            t_a = ctx.split_times[ctx.tree.nearest_splitting_ancestor(a, ctx.seen)]
            t_h = sched.scale_t_by_log_snr(t_a, s) if abs(s - 1) > 1e-8 else int(t_a)
            xs, src = sample_trunk_real(ctx.x[pool], ctx.y[pool], H4_N, t_h, sched, generator=g)
            cond = ctx.attrs[u].unsqueeze(0).expand(H4_N, -1)
            xg = ddim_sample(ctx.eps_fn, sched, xs, t_h, num_steps=ctx.num_steps, eta=0.0, cond=cond,
                             guidance_scale=w)
            pred = seen_arr[torch.argmax(seen_clf(xg)[:, seen_arr], dim=1)]
            per[str(u)] = {"depth": int(depth), "t_h": int(t_h), "fallback_root": bool(pool is inside and trunk != "T-real"),
                           "source_capture": float((pred == src).float().mean()),
                           "ancestor_capture": float(torch.isin(pred, ids).float().mean()),
                           "diversity": float(torch.var(xg, dim=0).sum()) / real_tr[u]}
        agg = {k: float(np.mean([r[k] for r in per.values()]))
               for k in ("source_capture", "ancestor_capture", "diversity")}
        print(f"  diag {trunk:10s}: src={agg['source_capture']:.3f} anc={agg['ancestor_capture']:.3f} "
              f"div={agg['diversity']:.3f}", flush=True)
        recs.append({"trunk": trunk, **agg, "per_class": per})
    torch.set_grad_enabled(True)
    return {"N": H4_N, "w": w, "s": s, "records": recs}


def run_seed(cfg: dict, seed: int) -> None:
    assert cfg["mode"] == "test" and "phase7" in cfg, "use configs/<ds>_test_phase7.yaml"
    ds = ds_name(cfg)
    ctx = Ctx(cfg, seed)
    reps = int(cfg["test"]["eval_repeats"])
    csv = str(ROOT / "results" / "results.csv")
    p3 = json.load(open(ROOT / "results" / f"test_{ds}_seed{seed}.json", encoding="utf-8"))["methods"]
    out = {"dataset": cfg["dataset"], "seed": seed, "fixed_t": int(cfg["phase7"]["fixed_t"]), "methods": {},
           "reproducibility": {}}
    sched_by_draw = {r: {} for r in range(reps)}
    for m in methods_for(cfg):
        key, rows = key_of(m), []
        for r in range(reps):
            t0 = time.time()
            sd = 1000 * seed + 100 + r  # same sampling seeds as the Phase 3 test run
            x_syn, y_syn, info = gen(ctx, m, sd)
            met, per_u, per_s = ctx.evaluate(x_syn, y_syn)
            pc = info["per_class"]
            if m["trunk"] in SAME_SCHEDULE:
                sched_by_draw[r][m["trunk"]] = [(p["class"], p["t_h"], p["t_start"], p["nfe"]) for p in pc]
            rows.append({"repeat": r, "mean_nfe": info["mean_nfe"], **met,
                         "per_unseen": {str(k): v for k, v in per_u.items()},
                         "per_seen": {str(k): v for k, v in per_s.items()},
                         "per_class_info": pc,
                         "n_fallback_root": int(sum(p["fallback_root"] for p in pc))})
            log_experiment_result(csv, f"phase7_{ds}_test_{key}_rep{r}", {**m, "train_config": cfg["train"]},
                                  cfg["dataset"], seed,
                                  {"mode": "test", "repeat": r, "mean_nfe": info["mean_nfe"], **met})
            print(f"  seed={seed} {key:32s} rep={r}: H={met['H']*100:5.2f} U={met['U']*100:5.2f} "
                  f"S={met['S']*100:5.2f} ZSL={met['ZSL']*100:5.2f} NFE={info['mean_nfe']:.1f} "
                  f"fallback={rows[-1]['n_fallback_root']} [{time.time()-t0:.0f}s]", flush=True)
        out["methods"][key] = {"config": m, "repeats": rows}
        if key in p3:  # T-noise / T-real reruns vs the Phase 3 test run
            d = [abs(a["H"] - b["H"]) for a, b in zip(rows, p3[key]["repeats"])]
            out["reproducibility"][key] = {"phase3_H": [b["H"] for b in p3[key]["repeats"]],
                                           "rerun_H": [a["H"] for a in rows], "max_abs_diff_H": max(d)}
            print(f"  reproducibility {key}: max |dH| vs Phase 3 = {max(d)*100:.4f} H points", flush=True)
        save_json(out, ROOT / "results" / f"test7_{ds}_seed{seed}.json")
    for r, by in sched_by_draw.items():  # pre-registered check: identical t_h and step counts per class
        assert by["T-real"] == by["T-rand-out"] == by["T-noise-th"], f"schedule mismatch in draw {r}"
    out["schedule_check"] = "T-real, T-rand-out and T-noise-th: identical per-class t_h, t_start and NFE in every draw"
    tr = next(m for m in cfg["test"]["methods"] if m["trunk"] == "T-real")
    diag = rand_out_diagnostics(ctx, float(tr["w"]), float(tr["s"]))
    save_json({"dataset": cfg["dataset"], "seed": seed, **diag}, ROOT / "results" / f"phase7_h4_{ds}_seed{seed}.json")
    save_json(out, ROOT / "results" / f"test7_{ds}_seed{seed}.json")
    print(f"Saved test7_{ds}_seed{seed}.json and phase7_h4_{ds}_seed{seed}.json", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--fixed-t-val", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    if args.fixed_t_val:
        fixed_t_val(cfg)
    elif args.summary:
        from phase7_summary import summarize
        summarize(cfg)
    else:
        run_seed(cfg, 0 if args.seed is None else args.seed)


if __name__ == "__main__":
    main()
