# Phase 3 H1 table: CUB (test split, 5 seeds, 3 sampling draws per seed)

| method | U | S | H | ZSL | dH vs T-noise | seeds better | Wilcoxon p (greater / two-sided) | dH 95% CI (classes) |
|---|---|---|---|---|---|---|---|---|
| T-noise_w1.0_N300_s1.0 | 41.13 ± 1.70 | 78.55 ± 0.61 | 53.95 ± 1.38 | 56.66 ± 1.41 | — | — | — | — |
| T-real_w1.0_N300_s0.75 | 45.01 ± 1.25 | 77.58 ± 0.52 | 56.96 ± 0.96 | 59.58 ± 0.75 | +3.01 | 5/5 | 0.031 / 0.062 | [-0.34, +6.51] |
| T-gauss_w1.0_N300_s1.0 | 45.77 ± 1.52 | 78.55 ± 0.39 | 57.81 ± 1.19 | 60.66 ± 1.15 | +3.87 | 5/5 | 0.031 / 0.062 | [+1.04, +7.01] |

Mean ± std over seeds (each seed averaged over its sampling draws). With 5 seeds the smallest possible Wilcoxon p is 0.031 one-sided and 0.062 two-sided.
Bootstrap CI resamples seen and unseen classes (per-class accuracy averaged over seeds and draws).
