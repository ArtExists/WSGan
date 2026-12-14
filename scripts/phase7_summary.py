"""Phase 7 summary (Step 5): tables, primary comparisons C1-C3 with code-computed outcome labels, secondary rows.

Reads results/test7_<ds>_seed<k>.json and phase7_h4_<ds>_seed<k>.json; writes results/phase7_controls_<ds>.md/.json.
Statistics are the Table 2 statistics (scripts/test_phase3.py::paired_table) with the reference as a parameter.
Decision rules and sentences are copied from results/phase7_controls_prereg.md.

Run: PYTHONPATH=".;scripts" python scripts/phase7_controls.py --config configs/<ds>_test_phase7.yaml --summary
"""

import json

import numpy as np

from phase3_common import ROOT, ds_name, save_json
from phase7_controls import key_of, methods_for
from test_phase3 import paired_table

# Pre-registered wording (prereg, "Wording fixed in advance"). Partial = supported sentence + PARTIAL_SUFFIX.
SENTENCES = {
    "C1": {"supported": "An unrelated seen feature at the same handover does worse: the relative matters.",
           "not supported": "At this handover any real seen feature works as well; the gain does not need the hierarchy."},
    "C2": {"supported": "Pure noise started at the same step does worse: the relative's faint signal matters.",
           "not supported": "The gain is explained by the shorter, shifted sampling schedule, not by the relative."},
    "C3": {"supported": "Per-node split times add value over one tuned handover.",
           "not supported": "A single validation-tuned handover does as well; split times guide the handover range "
                            "but per-class timing is not shown to matter.",
           "reversed": "One global handover is better."},
}
PARTIAL_SUFFIX = "consistent in direction, not significant at class level"


def outcome(d_per_seed: list, ci: list, allow_reversed: bool) -> str:
    """Prereg decision rule. d_per_seed in H points, ci = 95% class-bootstrap CI of dH."""
    d = np.asarray(d_per_seed)
    better, worse = int(np.sum(d > 0)), int(np.sum(d < 0))
    excludes0 = ci[0] > 0 or ci[1] < 0
    if better >= 4 and excludes0:
        return "supported"
    if better >= 4:
        return "partial"
    if allow_reversed and worse >= 4 and excludes0:
        return "reversed"
    return "not supported"


def sentence(control: str, label: str) -> str:
    if label == "partial":
        return f"{SENTENCES[control]['supported']} {PARTIAL_SUFFIX[0].upper()}{PARTIAL_SUFFIX[1:]}."
    return SENTENCES[control][label]


def summarize(cfg: dict) -> dict:
    ds = ds_name(cfg)
    runs, h4 = [], []
    for k in cfg["seeds"]:
        runs.append(json.load(open(ROOT / "results" / f"test7_{ds}_seed{k}.json", encoding="utf-8")))
        h4.append(json.load(open(ROOT / "results" / f"phase7_h4_{ds}_seed{k}.json", encoding="utf-8")))
    ms = methods_for(cfg)
    keys = [key_of(m) for m in ms]
    k_noise, k_real, k_out, k_th, k_fix = keys
    t_star = int(cfg["phase7"]["fixed_t"])
    seeds = [r["seed"] for r in runs]
    n = len(seeds)

    # reproducibility of the reruns vs Phase 3 (prereg: if any differ, the reruns are used; they are used here anyway)
    repro = {}
    for k in (k_noise, k_real):
        diffs = [r["reproducibility"][k]["max_abs_diff_H"] for r in runs]
        repro[k] = {"max_abs_diff_H_points": float(max(diffs) * 100), "per_seed": [float(x * 100) for x in diffs]}
    # root fallbacks of T-rand-out (per draw; identical across draws and seeds since the tree is fixed)
    fb = sorted({rep["n_fallback_root"] for r in runs for rep in r["methods"][k_out]["repeats"]})
    fb_idx = sorted({int(c["class"]) for r in runs for rep in r["methods"][k_out]["repeats"]
                     for c in rep["per_class_info"] if c["fallback_root"]})
    try:  # class names from att_splits.mat when the data is present locally
        from make_paper_pack import class_names
        names = class_names(cfg["dataset"])
    except Exception:
        names = None
    fb_classes = [f"{names[i]} (index {i})" if names else f"index {i}" for i in fb_idx]

    main = paired_table(cfg, runs, keys)                 # every method vs T-noise
    vs = {ref: paired_table(cfg, runs, keys, ref) for ref in (k_out, k_th, k_fix)}

    prim = []
    for cid, ref, alt, desc in (("C1", k_out, "greater", "H(T-real) - H(T-rand-out)"),
                                ("C2", k_th, "greater", "H(T-real) - H(T-noise-th)"),
                                ("C3", k_fix, "two-sided", f"H(T-real, per-node s) - H(T-real-fixed, t*={t_star})")):
        row = vs[ref]["methods"][k_real]
        dkey = "dH_vs_" + ref.split("_")[0]
        d = row[dkey]["per_seed"]
        ci = row["dH_ci95_classes"]
        label = outcome(d, ci, allow_reversed=(cid == "C3"))
        prim.append({"control": cid, "dH": desc, "alternative": alt, "reference": ref,
                     "dH_mean": row[dkey]["mean"], "dH_per_seed": d,
                     "n_seeds_better": row["n_seeds_better"], "n_seeds_worse": row["n_seeds_worse"],
                     "wilcoxon_greater_p": row.get("wilcoxon_greater_p"),
                     "wilcoxon_two_sided_p": row.get("wilcoxon_two_sided_p"),
                     "dH_ci95_classes": ci, "outcome": label, "sentence": sentence(cid, label)})

    th = main["methods"][k_th]
    diag = {}
    for trunk in ("T-real", "T-rand-out"):
        recs = [next(x for x in h["records"] if x["trunk"] == trunk) for h in h4]
        diag[trunk] = {m: {"mean": float(np.mean([r[m] for r in recs])), "per_seed": [float(r[m]) for r in recs]}
                       for m in ("source_capture", "ancestor_capture", "diversity")}
    nfe = {k: float(np.mean([rep["mean_nfe"] for r in runs for rep in r["methods"][k]["repeats"]])) for k in keys}

    out = {"dataset": cfg["dataset"], "seeds": seeds, "eval_repeats": main["eval_repeats"], "t_star": t_star,
           "prereg": "results/phase7_controls_prereg.md", "methods": main["methods"], "mean_nfe": nfe,
           "primary": prim,
           "secondary": {"schedule_effect": {"dH": "H(T-noise-th) - H(T-noise)", "alternative": "two-sided",
                                             "dH_mean": th["dH_vs_T-noise"]["mean"],
                                             "dH_per_seed": th["dH_vs_T-noise"]["per_seed"],
                                             "n_seeds_better": th["n_seeds_better"],
                                             "wilcoxon_two_sided_p": th.get("wilcoxon_two_sided_p"),
                                             "dH_ci95_classes": th["dH_ci95_classes"]},
                         "rand_out_diagnostics": {"N": h4[0]["N"], **diag}},
           "reproducibility": repro,
           "rand_out_root_fallbacks": {"n_per_draw": fb, "classes": fb_classes}}
    save_json(out, ROOT / "results" / f"phase7_controls_{ds}.json")

    f2 = lambda v: f"{v:.2f}"
    pv = lambda p: "n/a" if p is None else f"{p:.3f}"
    ci_s = lambda c: f"[{c[0]:+.2f}, {c[1]:+.2f}]"
    L = [f"# Phase 7 controls: {cfg['dataset']} (test split, {n} seeds, {main['eval_repeats']} sampling draws per seed)",
         "", "Pre-registration: results/phase7_controls_prereg.md. Frozen setting of T-real: "
         f"w={ms[1]['w']}, N={ms[1]['N']}, s={ms[1]['s']}. C3 handover t* = {t_star} (validation, commit a238c3d).",
         "", "## 1. All five methods (H %, mean ± std over seeds; ΔH vs T-noise)", "",
         "| method | U | S | H | ZSL | NFE | ΔH vs T-noise | seeds better | Wilcoxon p (greater / two-sided) | ΔH 95% CI (classes) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k in keys:
        r = main["methods"][k]
        pm = lambda mt: f"{r[mt]['mean']:.2f} ± {r[mt]['std']:.2f}"
        if k == k_noise:
            extra = "— | — | — | —"
        else:
            extra = (f"{r['dH_vs_T-noise']['mean']:+.2f} | {r['n_seeds_better']}/{n} | "
                     f"{pv(r.get('wilcoxon_greater_p'))} / {pv(r.get('wilcoxon_two_sided_p'))} | {ci_s(r['dH_ci95_classes'])}")
        L.append(f"| {k} | {pm('U')} | {pm('S')} | {pm('H')} | {pm('ZSL')} | {nfe[k]:.1f} | {extra} |")
    L += ["", "## 2. Primary comparisons (pre-registered; outcome label computed by code from the prereg rule)", "",
          "| control | ΔH | mean ΔH | ΔH per seed | seeds better / worse | Wilcoxon p (one-sided greater / two-sided) | ΔH 95% CI (classes) | outcome |",
          "|---|---|---|---|---|---|---|---|"]
    for p in prim:
        L.append(f"| {p['control']} | {p['dH']} | {p['dH_mean']:+.2f} | {', '.join(f'{x:+.2f}' for x in p['dH_per_seed'])} | "
                 f"{p['n_seeds_better']}/{p['n_seeds_worse']} | {pv(p['wilcoxon_greater_p'])} / {pv(p['wilcoxon_two_sided_p'])} | "
                 f"{ci_s(p['dH_ci95_classes'])} | **{p['outcome']}** |")
    L += ["", "Pre-registered sentences:"] + [f"- {p['control']} ({p['outcome']}): \"{p['sentence']}\"" for p in prim]
    L += ["", "Rule: supported = ΔH > 0 on ≥ 4/5 seeds and the class CI excludes 0; partial = ≥ 4/5 seeds, CI includes 0;",
          "reversed (C3 only) = ΔH < 0 on ≥ 4/5 seeds and the CI excludes 0; otherwise not supported.",
          "C1 and C2 are one-sided (ΔH > 0); C3 is two-sided. With 5 seeds the smallest Wilcoxon p is 0.031 one-sided",
          "and 0.062 two-sided.",
          "", "## 3. Secondary (descriptive only, no decision)", ""]
    se = out["secondary"]["schedule_effect"]
    L += [f"- Schedule effect H(T-noise-th) − H(T-noise): {se['dH_mean']:+.2f} "
          f"(per seed {', '.join(f'{x:+.2f}' for x in se['dH_per_seed'])}; {se['n_seeds_better']}/{n} seeds better; "
          f"Wilcoxon two-sided p {pv(se['wilcoxon_two_sided_p'])}; class CI {ci_s(se['dH_ci95_classes'])}).",
          "- Each control vs T-noise: table 1.",
          f"- T-rand-out diagnostics (Phase 4 H4 definitions, N = {h4[0]['N']} per class, mean over seeds):", "",
          "| start | source-class capture | ancestor capture | diversity ratio |", "|---|---|---|---|"]
    for trunk in ("T-real", "T-rand-out"):
        g = diag[trunk]
        L.append(f"| {trunk} | {g['source_capture']['mean']:.3f} | {g['ancestor_capture']['mean']:.3f} | "
                 f"{g['diversity']['mean']:.3f} |")
    L += ["", "## 4. Checks", "",
          f"- Reruns vs Phase 3 (results/test_{ds}_seed*.json), largest |ΔH| over seeds and draws: "
          + "; ".join(f"{k.split('_')[0]} {v['max_abs_diff_H_points']:.4f} H points" for k, v in repro.items())
          + ". All Phase 7 comparisons use the reruns.",
          f"- T-rand-out root fallbacks per draw: {', '.join(map(str, fb))}"
          + (f" (unseen class {', '.join(fb_classes)}; that class uses the T-real pool S(root))." if fb_classes else "."),
          "- T-real, T-rand-out and T-noise-th had identical per-class t_h, t_start and NFE in every draw "
          "(asserted during the runs).", ""]
    md = "\n".join(L)
    (ROOT / "results" / f"phase7_controls_{ds}.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    return out
