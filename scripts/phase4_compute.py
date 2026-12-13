"""Phase 4, compute: network evaluations (NFE) per synthetic sample and wall-clock per evaluation.

Parses the Phase 3 test logs (results/logs/log_test_<ds>.txt). Wall-clock is per (seed, draw):
generation of all unseen features + GZSL classifier training + evaluation, on a Kaggle T4.
The first T-gauss draw per seed also fits the Ledoit-Wolf Gaussians and is reported separately.
Writes results/phase4_compute.md and .json.
"""

import re
from collections import defaultdict

import numpy as np

from phase3_common import ROOT, save_json

PAT = re.compile(r"seed=(\d+) (\S+)\s+rep=(\d+): .*NFE=(\d+) \[(\d+)s\]")


def main() -> None:
    out, md = {}, ["# Phase 4: compute (test runs, Kaggle T4)", "",
                   "NFE = denoiser evaluations per synthetic sample (classifier-free guidance counts 2 per step). "
                   "Time = seconds per (seed, draw): generate all unseen features, train and evaluate the classifier.", "",
                   "| dataset | method | NFE | relative NFE | time (s), mean | first draw incl. Gaussian fit (s) |",
                   "|---|---|---|---|---|---|"]
    for ds in ("cub", "awa2"):
        rows = defaultdict(lambda: {"nfe": [], "t": [], "t_first": []})
        for line in open(ROOT / "results" / "logs" / f"log_test_{ds}.txt", encoding="utf-8"):
            m = PAT.search(line)
            if not m:
                continue
            _, key, rep, nfe, t = m.groups()
            r = rows[key]
            r["nfe"].append(int(nfe))
            (r["t_first"] if (key.startswith("T-gauss") and rep == "0") else r["t"]).append(int(t))
        base = next(np.mean(v["nfe"]) for k, v in rows.items() if k.startswith("T-noise"))
        out[ds] = {}
        for k, v in rows.items():
            e = {"nfe": float(np.mean(v["nfe"])), "rel_nfe": float(np.mean(v["nfe"]) / base),
                 "time_s": float(np.mean(v["t"])),
                 "time_first_s": float(np.mean(v["t_first"])) if v["t_first"] else None}
            out[ds][k] = e
            md.append(f"| {ds.upper()} | {k} | {e['nfe']:.0f} | {e['rel_nfe']:.2f} | {e['time_s']:.0f} | "
                      + (f"{e['time_first_s']:.0f}" if e["time_first_s"] else "—") + " |")
    save_json(out, ROOT / "results" / "phase4_compute.json")
    (ROOT / "results" / "phase4_compute.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
