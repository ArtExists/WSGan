"""Phase 4: link H3 and H4. Per unseen class, sibling / ancestor capture at the frozen T-real setting
(from results/phase4_h4_<ds>_seed*.json, averaged over seeds) against the depth of the nearest seen
ancestor and the per-class gain over T-noise (results/phase4_h3.json). No GPU.
Writes results/phase4_h3h4.md/.json and results/figures/phase4_h3h4_capture_vs_gain.png.
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from phase3_common import ROOT, save_json

LEVEL = {0: "root", 1: "order", 2: "family", 3: "genus"}


def main() -> None:
    h3 = json.load(open(ROOT / "results" / "phase4_h3.json", encoding="utf-8"))
    md = ["# Phase 4: sibling capture by ancestor depth, and its link to the per-class gain", "",
          "Capture at the frozen T-real handover (test split, mean over 5 seeds, N=200 per class). "
          "Gain = per-class GZSL accuracy, T-real minus T-noise (pp), from the H3 analysis.", ""]
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, ds in zip(axes, ("CUB", "AWA2")):
        runs = [json.load(open(p, encoding="utf-8"))
                for p in sorted((ROOT / "results").glob(f"phase4_h4_{ds.lower()}_seed*.json"))]
        rec = lambda h, trunk: next(r for r in h["records"] if r["trunk"] == trunk and r["tag"].startswith("s="))
        key = next(k for k in h3[ds]["methods"] if k.startswith("T-real_"))
        gains = h3[ds]["methods"][key]["per_class"]
        rows, out[ds] = [], {}
        for u in gains:
            sib = np.mean([rec(h, "T-real")["per_class"][u]["sibling_capture"] for h in runs])
            sib_sim = np.mean([rec(h, "T-real-sim")["per_class"][u]["sibling_capture"] for h in runs])
            anc = np.mean([rec(h, "T-real")["per_class"][u]["ancestor_capture"] for h in runs])
            rows.append((int(gains[u]["depth"]), sib, sib_sim, anc, gains[u]["gain"]))
        a = np.array(rows)
        md += [f"## {ds}", "", "| depth | n | sibling capture T-real | sibling capture T-real-sim | ancestor capture | mean gain (pp) |",
               "|---|---|---|---|---|---|"]
        for d in sorted(set(a[:, 0].astype(int))):
            m = a[a[:, 0] == d]
            md.append(f"| {LEVEL.get(d, d)} | {len(m)} | {m[:, 1].mean():.3f} | {m[:, 2].mean():.3f} | "
                      f"{m[:, 3].mean():.3f} | {m[:, 4].mean():+.2f} |")
            out[ds][LEVEL.get(d, str(d))] = {"n": int(len(m)), "sibling_capture": float(m[:, 1].mean()),
                                             "sibling_capture_sim": float(m[:, 2].mean()),
                                             "ancestor_capture": float(m[:, 3].mean()), "gain": float(m[:, 4].mean())}
        rho, p = spearmanr(a[:, 1], a[:, 4])
        out[ds]["spearman_sibling_vs_gain"] = {"rho": float(rho), "p": float(p), "n": int(len(a))}
        md += ["", f"Spearman (sibling capture vs gain), all {len(a)} classes: rho={rho:+.2f}, p={p:.3f}", ""]
        for d in sorted(set(a[:, 0].astype(int))):
            m = a[a[:, 0] == d]
            ax.scatter(m[:, 1], m[:, 4], s=22, alpha=0.7, label=f"{LEVEL.get(d, d)} (n={len(m)})")
        ax.axhline(0, c="k", lw=0.8)
        ax.set_xlabel("sibling capture at the frozen T-real handover")
        ax.set_ylabel("per-class gain over T-noise (pp)")
        ax.set_title(f"{ds} test: leakage vs gain (rho={rho:+.2f}, p={p:.3f})")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, title="nearest seen ancestor")
    fig.tight_layout()
    fp = ROOT / "results" / "figures" / "phase4_h3h4_capture_vs_gain.png"
    fig.savefig(fp, dpi=150)
    save_json(out, ROOT / "results" / "phase4_h3h4.json")
    (ROOT / "results" / "phase4_h3h4.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"Saved {fp}")


if __name__ == "__main__":
    main()
