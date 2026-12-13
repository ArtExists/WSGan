# Phase 3 gate (2026-12-14)

Data: xlsa17 Proposed Splits v2.0 (see `DATA_VERSIONS.md`). Settings were chosen on validation classes
(runs v5 and v6, rows in `results.csv`) and frozen in `configs/*_test*.yaml` (commit 2272f94) before any
test-class evaluation. Test runs: 5 training seeds on trainval, 3 sampling draws per seed, evaluated on
test_seen / test_unseen. Kaggle notebooks: `shreyaschangder/wsgan-phase3-test-cub`,
`evildeity/wsgan-phase3-test-awa2`.

## H1: warm start vs pure noise (test split)

| Dataset | Method | U | S | H | ZSL | ΔH | Seeds better | Wilcoxon p (one / two-sided) | ΔH 95% CI (classes) |
|---|---|---|---|---|---|---|---|---|---|
| CUB | T-noise (w=1, N=300) | 29.91 ± 0.69 | 62.20 ± 0.58 | 40.39 ± 0.67 | 48.37 ± 0.37 | — | — | — | — |
| CUB | T-real (s=0.75) | 32.11 ± 0.87 | 61.13 ± 0.40 | **42.09 ± 0.80** | 49.50 ± 0.82 | **+1.71** | 5/5 | 0.031 / 0.062 | [−0.50, +3.98] |
| CUB | T-gauss (s=1.0) | 29.49 ± 0.96 | 61.92 ± 0.84 | 39.93 ± 0.89 | 49.85 ± 0.56 | −0.45 | 3/5 | 0.688 / 0.812 | [−2.20, +1.37] |
| AWA2 | T-noise (w=0, N=3000) | 26.40 ± 1.02 | 84.54 ± 0.32 | 40.22 ± 1.22 | 46.32 ± 0.78 | — | — | — | — |
| AWA2 | T-real (s=2.0) | 29.24 ± 1.03 | 84.29 ± 0.24 | **43.41 ± 1.11** | 49.00 ± 0.89 | **+3.19** | 5/5 | 0.031 / 0.062 | **[+1.25, +5.66]** |
| AWA2 | T-gauss (s=2.0) | 27.78 ± 1.32 | 84.30 ± 0.38 | 41.76 ± 1.50 | 47.25 ± 1.48 | +1.55 | 5/5 | 0.031 / 0.062 | [−0.76, +4.48] |

Mean ± std over 5 seeds. With 5 seeds the smallest possible Wilcoxon p is 0.031 (one-sided, the H1
direction) and 0.062 (two-sided). The class bootstrap resamples seen and unseen classes.

**Result:** H1 holds for T-real on both datasets: it beats pure noise on every seed of each dataset.
The class-level CI excludes zero on AWA2 but not on CUB. The Gaussian trunk gives no gain on CUB and
a smaller, class-level-uncertain gain on AWA2.

**Kill criterion:** not triggered (it needs H1 to fail on both datasets).

## Caveats to carry into the paper

- The gains come from unseen accuracy (CUB +2.2 U, AWA2 +2.8 U) with seen accuracy flat or slightly lower.
- On AWA2 the validation-chosen handover is late: s=2.0 gives t_h = 986–990 (sqrt(alpha_bar) about
  0.016–0.022, against 0.003 at t=T). The warm start keeps only a small trace of the seen ancestor, so the
  AWA2 gain is evidence for a weak ancestor prior, not for handing over at the split time itself.
- Effect sizes are modest, and the base generator is well below recent published GZSL methods. A
  strong-generator result (ZeroDiff, Phase 5) would answer the obvious reviewer objection.
- AWA2 validation evaluation at N≤1000 was noisy (the same setting gave 43.9 and 38.4), which is why the
  test run averages 3 sampling draws per seed and uses N=3000.

## H2: handover time (validation)

Figures: `figures/phase3_h2_cub_val_seed0_e_cls.png`, `figures/phase3_h2_awa2_val_seed0_e_cls.png`.
H rises steadily with later handover and peaks at t = 900–980 (log-SNR about −4 to −7), inside the band
of E-cls split times; handing over earlier (t ≤ 850) is at or below pure noise and falls steadily, with ancestor
capture near 1.0. The curve is single-peaked, consistent with H2, but the peak is at the late end of the
grid and the split-time band itself is narrow.

## Split times

E-cls split times (test mode, seen trainval features): CUB t = 879–972, AWA2 t = 972–981. There is no
ordering by tree depth: classes separate late and roughly all at once, not coarse to fine.
