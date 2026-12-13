"""Phase 4, H3: per-class gain over T-noise versus the depth of the nearest seen ancestor.

Uses the saved Phase 3 test results (results/test_<ds>_seed<k>.json): per unseen class, the GZSL
accuracy of each warm start minus that of T-noise, averaged over seeds and sampling draws.
No GPU and no new evaluation. Writes results/phase4_h3_<ds>.json, results/phase4_h3.md and
results/figures/phase4_h3_depth.png (Fig 4).
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from phase3_common import ROOT, load_cfg, load_split_and_tree, save_json, seen_names

DATASETS = [("CUB", "configs/cub_test_phase3.yaml"), ("AWA2", "configs/awa2_test_phase3.yaml")]
LEVEL = {0: "root", 1: "order", 2: "family", 3: "genus"}


def per_class(ds: str, n_seeds: int = 5):
    """Return {method_key: {class_id: mean accuracy over seeds and draws}}."""
    out = {}
    for k in range(n_seeds):
        run = json.load(open(ROOT / "results" / f"test_{ds.lower()}_seed{k}.json", "r", encoding="utf-8"))
        for key, m in run["methods"].items():
            for r in m["repeats"]:
                for c, a in r["per_unseen"].items():
                    out.setdefault(key, {}).setdefault(int(c), []).append(a)
    return {key: {c: float(np.mean(v)) for c, v in d.items()} for key, d in out.items()}


def boot_mean_ci(v: np.ndarray, n: int = 5000, seed: int = 0):
    if len(v) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    b = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    md = ["# Phase 4, H3: gain over T-noise by depth of the nearest seen ancestor (test split)", "",
          "Per-class GZSL unseen accuracy, averaged over 5 seeds x 3 sampling draws; gain = method - T-noise "
          "(percentage points). CI: bootstrap over classes in the depth group.", ""]
    summary = {}
    for ax, (ds, cfg_path) in zip(axes, DATASETS):
        cfg = load_cfg(cfg_path)
        split, tree = load_split_and_tree(cfg)
        seen = set(seen_names(split))
        acc = per_class(ds)
        keys = [k for k in acc]
        base = next(k for k in keys if k.startswith("T-noise"))
        depth = {}
        for u in split.unseen_classes:
            _, d = tree.deepest_seen_ancestor(split.class_id_to_name[u], seen)
            depth[u] = d
        summary[ds] = {"depth_counts": {LEVEL.get(d, str(d)): int(sum(1 for x in depth.values() if x == d))
                                        for d in sorted(set(depth.values()))}, "methods": {}}
        md += [f"## {ds}", "",
               "Unseen classes per depth: " + ", ".join(f"{k} {v}" for k, v in summary[ds]["depth_counts"].items()),
               "", "| method | depth | n classes | mean gain | 95% CI | classes gaining |",
               "|---|---|---|---|---|---|"]
        for j, key in enumerate(k for k in keys if k != base):
            trunk = key.split("_")[0]
            us = sorted(depth)
            d_arr = np.array([depth[u] for u in us])
            g_arr = np.array([(acc[key][u] - acc[base][u]) * 100 for u in us])
            rho, p = spearmanr(d_arr, g_arr) if len(set(d_arr)) > 1 else (float("nan"), float("nan"))
            rows = {}
            for d in sorted(set(d_arr)):
                g = g_arr[d_arr == d]
                lo, hi = boot_mean_ci(g)
                rows[LEVEL.get(int(d), str(d))] = {"n": int(len(g)), "mean_gain": float(g.mean()),
                                                   "ci95": [lo, hi], "n_positive": int((g > 0).sum())}
                md.append(f"| {trunk} | {LEVEL.get(int(d), d)} | {len(g)} | {g.mean():+.2f} | "
                          f"[{lo:+.2f}, {hi:+.2f}] | {(g > 0).sum()}/{len(g)} |")
            summary[ds]["methods"][key] = {"by_depth": rows, "spearman_rho": float(rho), "spearman_p": float(p),
                                           "per_class": {str(u): {"depth": int(depth[u]), "gain": float(gg)}
                                                         for u, gg in zip(us, g_arr)}}
            md.append(f"| {trunk} | all (Spearman depth vs gain) | {len(us)} | {g_arr.mean():+.2f} | "
                      f"rho={rho:+.2f}, p={p:.3f} | {(g_arr > 0).sum()}/{len(us)} |")
            off = -0.12 if j == 0 else 0.12
            jit = np.random.default_rng(j).uniform(-0.05, 0.05, len(us))
            ax.scatter(d_arr + off + jit, g_arr, s=14, alpha=0.5, label=f"{trunk} (per class)")
            ds_sorted = sorted(set(d_arr))
            ax.errorbar(np.array(ds_sorted) + off, [rows[LEVEL.get(int(d), str(d))]["mean_gain"] for d in ds_sorted],
                        yerr=np.array([[rows[LEVEL.get(int(d), str(d))]["mean_gain"] - rows[LEVEL.get(int(d), str(d))]["ci95"][0],
                                        rows[LEVEL.get(int(d), str(d))]["ci95"][1] - rows[LEVEL.get(int(d), str(d))]["mean_gain"]]
                                       for d in ds_sorted]).T,
                        fmt="D-", ms=7, capsize=4, lw=2, label=f"{trunk} mean, 95% CI")
        md.append("")
        ax.axhline(0, c="k", lw=0.8)
        present = sorted(set(depth.values()))
        ax.set_xticks(present)
        ax.set_xticklabels([f"{LEVEL.get(d, d)}\n(n={summary[ds]['depth_counts'][LEVEL.get(d, str(d))]})" for d in present])
        ax.set_xlabel("depth of nearest seen ancestor")
        ax.set_ylabel("per-class GZSL accuracy gain over T-noise (pp)")
        ax.set_title(f"{ds} test: gain vs ancestor depth (H3)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    fp = ROOT / "results" / "figures" / "phase4_h3_depth.png"
    fig.savefig(fp, dpi=150)
    save_json(summary, ROOT / "results" / "phase4_h3.json")
    (ROOT / "results" / "phase4_h3.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"Saved {fp}")


if __name__ == "__main__":
    main()
