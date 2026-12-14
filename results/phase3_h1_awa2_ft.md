# Phase 3 H1 table: AWA2 (test split, 5 seeds, 3 sampling draws per seed)

| method | U | S | H | ZSL | dH vs T-noise | seeds better | Wilcoxon p (greater / two-sided) | dH 95% CI (classes) |
|---|---|---|---|---|---|---|---|---|
| T-noise_w0.0_N3000_s1.0 | 15.06 ± 1.50 | 90.60 ± 0.28 | 25.79 ± 2.21 | 41.87 ± 1.07 | — | — | — | — |
| T-real_w0.0_N3000_s2.0 | 21.42 ± 3.17 | 90.42 ± 0.44 | 34.49 ± 4.10 | 45.99 ± 3.13 | +8.70 | 5/5 | 0.031 / 0.062 | [+5.33, +12.35] |
| T-gauss_w0.0_N3000_s2.0 | 22.61 ± 3.19 | 90.37 ± 0.48 | 36.03 ± 4.08 | 45.91 ± 3.02 | +10.23 | 5/5 | 0.031 / 0.062 | [+6.52, +13.81] |

Mean ± std over seeds (each seed averaged over its sampling draws). With 5 seeds the smallest possible Wilcoxon p is 0.031 one-sided and 0.062 two-sided.
Bootstrap CI resamples seen and unseen classes (per-class accuracy averaged over seeds and draws).
