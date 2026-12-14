"""Build paper_pack/: everything needed to write the paper from the results so far, in one folder.

Copies figures, tables, raw result files, trees, frozen configs and phase reports, and derives tidy CSVs
from the JSON results (no new experiments, no new numbers). OVERVIEW.md is written by hand and kept.
Re-run after new results (e.g. ZeroDiff): python scripts/make_paper_pack.py
"""

import csv
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
P = ROOT / "paper_pack"
DS = {"CUB": "cub", "AWA2": "awa2"}
LEVEL = {0: "root", 1: "order", 2: "family", 3: "genus", 4: "species"}

FIGURES = {
    # paper slot -> (source file, pack name)
    "Fig1_schematic.png": "fig1_schematic.png",
    "Fig1_schematic.pdf": "fig1_schematic.pdf",
    "Fig2_toy_W2_vs_handover.png": "phase1_toy_gate_v2.png",
    "Fig2b_toy_training_budget.png": "phase1_task_b_budget.png",
    "Fig2c_toy_nongaussian.png": "phase1_task_f_nongaussian.png",
    "Fig3_H2_handover_CUB_val.png": "phase3_h2_cub_val_seed0_e_cls.png",
    "Fig3_H2_handover_AWA2_val.png": "phase3_h2_awa2_val_seed0_e_cls.png",
    "Fig3b_split_time_curves_CUB_val.png": "phase3_split_times_cub_val_seed0.png",
    "Fig3b_split_time_curves_AWA2_val.png": "phase3_split_times_awa2_val_seed0.png",
    "Fig4_H3_gain_vs_depth.png": "phase4_h3_depth.png",
    "Fig5_H4_leakage_diversity_CUB.png": "phase4_h4_cub.png",
    "Fig5_H4_leakage_diversity_AWA2.png": "phase4_h4_awa2.png",
    "Fig6_leakage_vs_gain_per_class.png": "phase4_h3h4_capture_vs_gain.png",
    "App_train_loss_CUB_val.png": "phase3_cub_val_train_loss_seed0.png",
    "App_train_loss_AWA2_val.png": "phase3_awa2_val_n3000_train_loss_seed0.png",
    "App_H4_ft_features_CUB.png": "phase4_h4_cub_ft.png",
    "App_H4_ft_features_AWA2.png": "phase4_h4_awa2_ft.png",
}
TABLES = ["phase3_h1_cub.md", "phase3_h1_awa2.md", "phase4_table2_cub.md", "phase4_table2_awa2.md",
          "phase4_h3.md", "phase4_h3h4.md", "phase4_val_ablation.md", "phase4_compute.md",
          "phase4_table2_cub_ft.md", "phase4_table2_awa2_ft.md",
          "phase7_controls_cub.md", "phase7_controls_awa2.md"]
CONTEXT = ["phase1_fixes.md", "phase3_gate.md", "phase4_gate.md", "DATA_VERSIONS.md",
           "phase5_pilot_prereg.md", "phase5_pilot.md", "phase5_zerodiff_notes.md",
           "phase6_strong_features_plan.md", "phase6_strong_features.md", "phase7_controls_prereg.md"]


def write_csv(path: Path, header: list, rows: list) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def class_names(ds: str):
    """Class names from att_splits.mat if the data is present locally; else None."""
    try:
        from scipy.io import loadmat
        for p in (ROOT / "data").rglob("att_splits.mat"):
            if p.parent.name.upper() == ds.upper():
                return [str(np.ravel(n)[0]).strip() for n in loadmat(p)["allclasses_names"].ravel()]
    except Exception:
        pass
    return None


def main() -> None:
    for sub in ("figures", "tables", "data", "data/raw", "context", "context/configs", "context/trees"):
        (P / sub).mkdir(parents=True, exist_ok=True)

    for dst, src in FIGURES.items():
        shutil.copy2(R / "figures" / src, P / "figures" / dst)
    for t in TABLES:
        shutil.copy2(R / t, P / "tables" / t)
    for c in CONTEXT:
        shutil.copy2(R / c, P / "context" / c)
    shutil.copy2(ROOT / "PLAN.md", P / "context" / "PLAN.md")
    shutil.copy2(R / "results.csv", P / "data" / "results.csv")
    for pat in ("test_*_seed*.json", "test4_*_seed*.json", "phase4_h4_*_seed*.json", "sweep_*_val_*.json",
                "split_times_*.json", "phase4_alpha_*_val.json", "phase3_h1_*.json", "phase4_table2_*.json",
                "phase4_h3.json", "phase4_h3h4.json", "phase4_compute.json", "zerodiff_*_pilot_seed*.json",
                "test7_*_seed*.json", "phase7_h4_*_seed*.json", "phase7_controls_*.json", "phase7_fixed_t_*_val.json"):
        for f in R.glob(pat):
            shutil.copy2(f, P / "data" / "raw" / f.name)
    for f in (ROOT / "trees").glob("*"):
        shutil.copy2(f, P / "context" / "trees" / f.name)
    for c in ("cub_test.yaml", "awa2_test.yaml", "cub_test_phase3.yaml", "awa2_test_phase3.yaml",
              "cub_val.yaml", "awa2_val.yaml", "cub_val_phase3.yaml", "awa2_val_phase3.yaml",
              "cub_test_ft.yaml", "awa2_test_ft.yaml", "cub_test_phase3_ft.yaml", "awa2_test_phase3_ft.yaml",
              "cub_test_phase7.yaml", "awa2_test_phase7.yaml"):
        if (ROOT / "configs" / c).exists():
            shutil.copy2(ROOT / "configs" / c, P / "context" / "configs" / c)

    # 1. main results (Table 1 + Table 2 rows, test split)
    rows = []
    for ds, d in DS.items():
        t = json.load(open(R / f"phase4_table2_{d}.json", encoding="utf-8"))
        for key, m in t["methods"].items():
            c = m["config"]
            dh = m.get("dH_vs_T-noise", {}).get("mean")
            ci = m.get("dH_ci95_classes") or [None, None]
            rows.append([ds, c["trunk"], c.get("w"), c.get("N"), c.get("s"), c.get("alpha"),
                         *(round(m[k]["mean"], 2) for k in ("U", "S", "H", "ZSL")),
                         round(m["H"]["std"], 2),
                         None if dh is None else round(dh, 2),
                         None if ci[0] is None else round(ci[0], 2), None if ci[1] is None else round(ci[1], 2),
                         m.get("n_seeds_better"), m.get("wilcoxon_greater_p"), m.get("wilcoxon_two_sided_p"),
                         t["n_seeds"], t["eval_repeats"]])
    write_csv(P / "data" / "main_results_test.csv",
              ["dataset", "method", "w", "N", "s", "alpha", "U", "S", "H", "ZSL", "H_std_over_seeds",
               "dH_vs_T-noise", "dH_ci95_lo_classes", "dH_ci95_hi_classes", "seeds_better",
               "wilcoxon_p_one_sided", "wilcoxon_p_two_sided", "n_seeds", "draws_per_seed"], rows)

    # 2. per-seed H (test)
    rows = []
    for ds, d in DS.items():
        t = json.load(open(R / f"phase4_table2_{d}.json", encoding="utf-8"))
        for key, m in t["methods"].items():
            for k, h in zip(t["seeds"], m["H"]["per_seed"]):
                rows.append([ds, m["config"]["trunk"], k, round(h, 3)])
    write_csv(P / "data" / "per_seed_H_test.csv", ["dataset", "method", "seed", "H"], rows)

    # 3. per-class gain, depth and leakage (test)
    h3 = json.load(open(R / "phase4_h3.json", encoding="utf-8"))
    rows = []
    for ds, d in DS.items():
        names = class_names(ds)
        h4 = [json.load(open(p, encoding="utf-8")) for p in sorted(R.glob(f"phase4_h4_{d}_seed*.json"))]
        frozen = lambda h, tr: next(r for r in h["records"] if r["trunk"] == tr and r["tag"].startswith("s="))
        meth = h3[ds]["methods"]
        k_real = next(k for k in meth if k.startswith("T-real_"))
        k_gauss = next(k for k in meth if k.startswith("T-gauss_"))
        for u, g in meth[k_real]["per_class"].items():
            sib = np.mean([frozen(h, "T-real")["per_class"][u]["sibling_capture"] for h in h4])
            sib_sim = np.mean([frozen(h, "T-real-sim")["per_class"][u]["sibling_capture"] for h in h4])
            anc = np.mean([frozen(h, "T-real")["per_class"][u]["ancestor_capture"] for h in h4])
            rows.append([ds, u, names[int(u)] if names else "", LEVEL.get(g["depth"], g["depth"]),
                         round(g["gain"], 2), round(meth[k_gauss]["per_class"][u]["gain"], 2),
                         round(sib, 3), round(sib_sim, 3), round(anc, 3)])
    write_csv(P / "data" / "per_class_gain_depth_leakage_test.csv",
              ["dataset", "class_index", "class_name", "nearest_seen_ancestor_level", "gain_T-real_pp",
               "gain_T-gauss_pp", "sibling_capture_T-real", "sibling_capture_T-real-sim",
               "ancestor_capture_T-real"], rows)

    # 4. H4 curves vs handover time (test, mean and std over seeds)
    rows = []
    for ds, d in DS.items():
        h4 = [json.load(open(p, encoding="utf-8")) for p in sorted(R.glob(f"phase4_h4_{d}_seed*.json"))]
        for r0 in h4[0]["records"]:
            recs = [next(r for r in h["records"] if r["trunk"] == r0["trunk"] and r["tag"] == r0["tag"]) for h in h4]
            vals = {}
            for k in ("sibling_capture", "ancestor_capture", "diversity"):
                v = [r[k] for r in recs if r.get(k) is not None and np.isfinite(r[k])]
                vals[k] = (round(float(np.mean(v)), 4), round(float(np.std(v)), 4)) if v else ("", "")
            rows.append([ds, r0["trunk"], r0["tag"], *vals["sibling_capture"], *vals["ancestor_capture"],
                         *vals["diversity"], len(h4)])
    write_csv(P / "data" / "h4_leakage_diversity_test.csv",
              ["dataset", "trunk", "handover (t=absolute step, s=frozen scale)", "sibling_capture_mean",
               "sibling_capture_std", "ancestor_capture_mean", "ancestor_capture_std", "diversity_mean",
               "diversity_std", "n_seeds"], rows)

    # 5. H2 curve: validation H vs absolute handover time, plus split-time markers
    rows = []
    for ds, d in DS.items():
        s = json.load(open(R / f"sweep_{d}_val_seed0_e_cls.json", encoding="utf-8"))
        for r in s["records"]:
            rows.append([ds, r["trunk"], r["w"], r["N"], r["s"], r["t_abs"],
                         round(r["H"] * 100, 2), round(r["U"] * 100, 2), round(r["S"] * 100, 2),
                         r.get("ancestor_capture"), r.get("mean_nfe")])
    write_csv(P / "data" / "validation_sweep_all_settings.csv",
              ["dataset", "trunk", "w", "N", "s (relative to split time)", "t_abs (absolute handover step)",
               "H", "U", "S", "ancestor_capture", "NFE"], rows)

    # 6. split times per tree node (E-cls on test/trainval; E-cls and E-com on validation)
    rows = []
    for ds, d in DS.items():
        for mode in ("test", "val"):
            st = json.load(open(R / f"split_times_{d}_{mode}_seed0.json", encoding="utf-8"))["nodes"]
            for node, v in st.items():
                rows.append([ds, mode, node, LEVEL.get(v.get("depth"), v.get("depth")), v.get("n_children"),
                             v.get("n_samples"), len(v.get("unseen_users", [])), v.get("t_e_cls"),
                             None if v.get("log_snr_e_cls") is None else round(v["log_snr_e_cls"], 2),
                             v.get("t_e_com", ""), json.dumps(v.get("t_e_cls_by_delta", {}))])
    write_csv(P / "data" / "split_times_by_node.csv",
              ["dataset", "split (test=trainval features, val=train features)", "node", "level", "n_children",
               "n_seen_samples", "n_unseen_classes_using_node", "t_E-cls (delta=0.05)", "log_snr_E-cls",
               "t_E-com (val only)", "t_E-cls_by_delta"], rows)

    # 7. alpha-mix validation curves
    rows = []
    for ds, d in DS.items():
        a = json.load(open(R / f"phase4_alpha_{d}_val.json", encoding="utf-8"))
        for al, h in a["val_H_by_alpha"].items():
            rows.append([ds, float(al), round(h * 100, 2), a["alpha"]])
    write_csv(P / "data" / "alpha_mix_validation_curve.csv", ["dataset", "alpha", "val_H", "alpha_chosen"], rows)

    # 8. Phase 5: ZeroDiff pilot (warm start on ZeroDiff, 30 + 30 epochs, seed 0, 3 paired draws)
    rows, summ = [], {}
    for ds, d in DS.items():
        z = json.load(open(R / f"zerodiff_{d}_pilot_seed0.json", encoding="utf-8"))
        for dr in z["draws"]:
            base = dr["methods"]["T-noise"]["final"]["H"]
            for m, v in dr["methods"].items():
                f, b = v["final"], v["best"]
                rows.append([ds, dr["draw"], m, round(f["U"], 2), round(f["S"], 2), round(f["H"], 2),
                             round(f["H"] - base, 2), round(b["H"], 2)])
                summ.setdefault((ds, m), []).append((f["H"], f["H"] - base, b["H"]))
    write_csv(P / "data" / "zerodiff_pilot_test.csv",
              ["dataset", "draw", "method", "U_final", "S_final", "H_final", "dH_vs_T-noise_final",
               "H_best_classifier_epoch"], rows)
    lines = ["# Phase 5 pilot: warm start on ZeroDiff (test, H %, seed 0, 30 + 30 epochs, mean of 3 paired draws)",
             "", "| Dataset | Method | H (final epoch) | ΔH vs T-noise | ΔH per draw | H (best classifier epoch) |",
             "|---|---|---|---|---|---|"]
    for (ds, m), v in summ.items():
        n = len(v)
        lines.append(f"| {ds} | {m} | {sum(x[0] for x in v) / n:.2f} | {sum(x[1] for x in v) / n:+.2f} | "
                     f"{', '.join(f'{x[1]:+.2f}' for x in v)} | {sum(x[2] for x in v) / n:.2f} |")
    lines += ["", "Pre-registered rule (context/phase5_pilot_prereg.md): continue only if mean ΔH(T-real_kpred) >= +1.0",
              "on a dataset with ΔH > 0 on all 3 draws. Not met on either dataset, so ZeroDiff training stopped."]
    (P / "tables" / "phase5_zerodiff_pilot.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 9. Phase 6: same generator on ZeroDiff's fine-tuned ce_ce features (frozen settings, 5 seeds x 3 draws)
    rows, rows_seed = [], []
    for ds, d in DS.items():
        for feat, tag in (("res101", ""), ("ce_ce", "_ft")):
            t = json.load(open(R / f"phase4_table2_{d}{tag}.json", encoding="utf-8"))
            for key, m in t["methods"].items():
                dh = m.get("dH_vs_T-noise", {}).get("mean")
                ci = m.get("dH_ci95_classes") or [None, None]
                rows.append([ds, feat, m["config"]["trunk"],
                             *(round(m[k]["mean"], 2) for k in ("U", "S", "H", "ZSL")), round(m["H"]["std"], 2),
                             None if dh is None else round(dh, 2),
                             None if ci[0] is None else round(ci[0], 2), None if ci[1] is None else round(ci[1], 2),
                             m.get("n_seeds_better"), m.get("wilcoxon_greater_p"), m.get("wilcoxon_two_sided_p")])
                if tag:
                    for k, h in zip(t["seeds"], m["H"]["per_seed"]):
                        rows_seed.append([ds, m["config"]["trunk"], k, round(h, 3)])
    write_csv(P / "data" / "strong_features_test.csv",
              ["dataset", "features", "method", "U", "S", "H", "ZSL", "H_std_over_seeds", "dH_vs_T-noise",
               "dH_ci95_lo_classes", "dH_ci95_hi_classes", "seeds_better", "wilcoxon_p_one_sided",
               "wilcoxon_p_two_sided"], rows)
    write_csv(P / "data" / "per_seed_H_test_ft.csv", ["dataset", "method", "seed", "H"], rows_seed)

    # 10. Phase 7: three sampling-only controls (context/phase7_controls_prereg.md), 5 seeds x 3 draws
    rows, rows_seed, rows_val = [], [], []
    for ds, d in DS.items():
        t = json.load(open(R / f"phase7_controls_{d}.json", encoding="utf-8"))
        prim = {p["reference"]: p for p in t["primary"]}
        for key, m in t["methods"].items():
            c = m["config"]
            dh = m.get("dH_vs_T-noise", {}).get("mean")
            ci = m.get("dH_ci95_classes") or [None, None]
            p = prim.get(key)
            rows.append([ds, c["trunk"], c.get("w"), c.get("N"), c.get("s"), c.get("t"),
                         *(round(m[k]["mean"], 2) for k in ("U", "S", "H", "ZSL")), round(m["H"]["std"], 2),
                         round(t["mean_nfe"][key], 1),
                         None if dh is None else round(dh, 2),
                         None if ci[0] is None else round(ci[0], 2), None if ci[1] is None else round(ci[1], 2),
                         m.get("n_seeds_better"), m.get("wilcoxon_greater_p"), m.get("wilcoxon_two_sided_p"),
                         *((p["control"], round(p["dH_mean"], 2), p["n_seeds_better"], p["n_seeds_worse"],
                            p["wilcoxon_greater_p"], p["wilcoxon_two_sided_p"], round(p["dH_ci95_classes"][0], 2),
                            round(p["dH_ci95_classes"][1], 2), p["outcome"]) if p else (None,) * 9),
                         len(t["seeds"]), t["eval_repeats"]])
            for k, h in zip(t["seeds"], m["H"]["per_seed"]):
                rows_seed.append([ds, c["trunk"], k, round(h, 3)])
        v = json.load(open(R / f"phase7_fixed_t_{d}_val.json", encoding="utf-8"))
        for tt, e in [(str(x), v["fixed"][str(x)]) for x in v["grid"]] + [("per-node", v["per_node"])]:
            for dr in e["draws"]:
                rows_val.append([ds, tt, dr["repeat"], round(dr["H"] * 100, 2), round(dr["U"] * 100, 2),
                                 round(dr["S"] * 100, 2), round(e["mean_H"] * 100, 2),
                                 int(tt == str(v["t_star"])), int(tt in map(str, v["tie_candidates"]))])
    write_csv(P / "data" / "controls_test.csv",
              ["dataset", "method", "w", "N", "s", "t_fixed", "U", "S", "H", "ZSL", "H_std_over_seeds", "mean_NFE",
               "dH_vs_T-noise", "dH_ci95_lo_classes", "dH_ci95_hi_classes", "seeds_better_vs_T-noise",
               "wilcoxon_p_one_sided_vs_T-noise", "wilcoxon_p_two_sided_vs_T-noise",
               "primary_control", "primary_dH_T-real_minus_this", "primary_seeds_better", "primary_seeds_worse",
               "primary_wilcoxon_p_one_sided", "primary_wilcoxon_p_two_sided", "primary_dH_ci95_lo_classes",
               "primary_dH_ci95_hi_classes", "primary_outcome", "n_seeds", "draws_per_seed"], rows)
    write_csv(P / "data" / "per_seed_H_controls.csv", ["dataset", "method", "seed", "H"], rows_seed)
    write_csv(P / "data" / "fixed_t_validation.csv",
              ["dataset", "handover_t", "draw", "H", "U", "S", "mean_H_over_draws", "selected_t_star",
               "within_0.10_H_of_best"], rows_val)

    print(f"paper_pack built at {P}")
    for sub in ("figures", "tables", "data", "data/raw", "context"):
        print(f"  {sub}: {len([f for f in (P / sub).iterdir() if f.is_file()])} files")


if __name__ == "__main__":
    main()
