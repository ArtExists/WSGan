"""Phase 4, Table 2 (validation part): guidance scale w and samples per class N, from the Phase 3
validation sweeps (results/sweep_<ds>_val_seed0_e_cls.json, seed 0). For each trunk, best H over the
other settings at each value of w, and at each value of N. Validation classes only; one seed.
Writes results/phase4_val_ablation.md.
"""

import json

from phase3_common import ROOT


def main() -> None:
    md = ["# Phase 4, Table 2 (validation): guidance scale and N", "",
          "Best validation H (%) for each value, maximised over the other settings (s for warm starts). "
          "One seed, from the Phase 3 sweeps (CUB: run v5, AWA2: run v6). Validation only, never used on test.", ""]
    for ds in ("cub", "awa2"):
        recs = [r for r in json.load(open(ROOT / "results" / f"sweep_{ds}_val_seed0_e_cls.json", encoding="utf-8"))["records"]
                if r["t_abs"] is None]
        trunks = sorted({r["trunk"] for r in recs}, key=lambda t: ["T-noise", "T-real", "T-gauss"].index(t))
        for var in ("w", "N"):
            vals = sorted({r[var] for r in recs})
            md += [f"## {ds.upper()}: {var}", "", "| trunk | " + " | ".join(f"{var}={v}" for v in vals) + " |",
                   "|---" * (len(vals) + 1) + "|"]
            for t in trunks:
                cells = []
                for v in vals:
                    rs = [r for r in recs if r["trunk"] == t and r[var] == v]
                    cells.append(f"{max(r['H'] for r in rs) * 100:.2f}" if rs else "—")
                md.append(f"| {t} | " + " | ".join(cells) + " |")
            md.append("")
    (ROOT / "results" / "phase4_val_ablation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
