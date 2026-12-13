# Phase 4 gate (2026-12-14): all figures drafted

Test results use the Phase 3 test checkpoints (5 seeds, trainval) and the Phase 3 sampling seeds, so every
row is paired with the T-noise row. Kaggle notebooks: `shreyaschangder/wsgan-phase4-cub`,
`evildeity/wsgan-phase4-awa2` (commit eaf592a).

## Figures and tables

| Item | File | Status |
|---|---|---|
| Table 1, main GZSL results (H1) | `phase3_gate.md`, `phase3_h1_{cub,awa2}.md` | done |
| Fig 3, H vs handover time (H2) | `figures/phase3_h2_{cub,awa2}_val_seed0_e_cls.png` | done (validation) |
| Fig 4, gain vs ancestor depth (H3) | `figures/phase4_h3_depth.png`, `phase4_h3.md` | done |
| Fig 5, sibling capture and diversity vs t_h (H4) | `figures/phase4_h4_{cub,awa2}.png` | done |
| H3/H4 link: leakage vs gain per class | `figures/phase4_h3h4_capture_vs_gain.png`, `phase4_h3h4.md` | done |
| Table 2, ablations (test): trunk type, T-real-sim, alpha-mix | `phase4_table2_{cub,awa2}.md` | done |
| Table 2, ablations (validation): guidance w, N | `phase4_val_ablation.md` | done |
| Table 2, split-time estimator E-cls vs E-com | — | **not done on test** (E-com only on validation) |
| Appendix, compute | `phase4_compute.md` | done (alpha-mix costs 2x NFE) |
| Fig 1 schematic, Fig 2 toy | Phase 1 figures; schematic not drawn | for Phase 6 |

## Table 2 (test split, 5 seeds x 3 draws; ΔH vs T-noise, 95% CI over classes)

| Method | CUB H | CUB ΔH [CI] | AWA2 H | AWA2 ΔH [CI] |
|---|---|---|---|---|
| T-noise | 40.39 | — | 40.22 | — |
| T-real | 42.09 | **+1.71** [−0.50, +3.98] | 43.41 | +3.19 [+1.25, +5.66] |
| T-real-sim | 40.40 | +0.01 [−1.99, +2.12] | 44.53 | **+4.32** [+2.17, +6.85] |
| T-gauss | 39.93 | −0.45 [−2.20, +1.37] | 41.76 | +1.55 [−0.76, +4.48] |
| alpha-mix | 40.91 (α=0.1) | +0.52 [−0.10, +1.16] | 41.82 (α=0.5) | +1.61 [−5.68, +6.93] |

All warm starts and alpha-mix win 5/5 seeds except CUB T-gauss (3/5) and CUB T-real-sim (4/5).

- **alpha tuning:** chosen on validation only. CUB: α=0.1 (grid 0–0.5, interior optimum). AWA2: the first grid stopped at 0.5 with validation H still rising, so it was widened to 0.9 (run `evildeity/wsgan-phase4b-awa2`, commit b150518). Validation H by α: 0: 43.15, 0.1: 43.92, 0.2: 44.99, 0.3: 45.64, **0.5: 46.51**, 0.6: 46.22, 0.7: 44.16, 0.8: 39.69, 0.9: 32.70. α=0.5 is an interior optimum; the rerun reproduced the AWA2 alpha-mix test rows exactly (every seed and draw).
- alpha-mix on AWA2 mostly raises seen accuracy (S 86.65 vs 84.54), not unseen.

## Findings

- **H3 (depth): not supported as stated.** The gain is concentrated at family depth (CUB T-real +7.1 pp,
  17 classes; AWA2 +4.6 pp, 5 classes). On CUB, genus-level classes (29) gain nothing on average (−0.4 pp).
- **H4 (leakage): supported.** Sibling capture rises steeply as the handover moves earlier, to about 0.98
  at t=500 on both datasets. At the frozen settings it is moderate (CUB T-real 0.39, AWA2 0.17).
  T-gauss lowers ancestor capture only slightly and also has the lowest diversity.
- **H3 and H4 together:** on CUB, genus-level classes have the highest sibling capture (0.46, vs 0.33 at
  family) and no gain, and T-real-sim (closest seen class) raises sibling capture everywhere and loses the
  CUB gain. This fits "close relatives leak". Per class, however, sibling capture and gain are only weakly
  related (CUB Spearman rho = −0.15, p = 0.29), so this is a group-level pattern, not a proven mechanism.
- **Dataset difference:** on coarse-grained AWA2 the closest seen class helps most (T-real-sim best);
  on fine-grained CUB it leaks (T-real-sim no gain), and a random relative of the ancestor is better.
- **Robustness (validation):** T-real beats T-noise at every guidance scale and every N tried, on both
  datasets; T-gauss falls below T-noise at CUB N=100, AWA2 w=2 and AWA2 N=3000 (`phase4_val_ablation.md`).
- **Compute:** warm starts cost 0.93–1.02x the NFE of T-noise; alpha-mix costs 2x (parent and child samples).
