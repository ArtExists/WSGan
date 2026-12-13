# Phase 4 Table 2 rows: CUB (test split, 5 seeds, 3 sampling draws per seed)

| method | U | S | H | ZSL | dH vs T-noise | seeds better | Wilcoxon p (greater / two-sided) | dH 95% CI (classes) |
|---|---|---|---|---|---|---|---|---|
| T-noise_w1.0_N300_s1.0 | 29.91 ± 0.69 | 62.20 ± 0.58 | 40.39 ± 0.67 | 48.37 ± 0.37 | — | — | — | — |
| T-real_w1.0_N300_s0.75 | 32.11 ± 0.87 | 61.13 ± 0.40 | 42.09 ± 0.80 | 49.50 ± 0.82 | +1.71 | 5/5 | 0.031 / 0.062 | [-0.50, +3.98] |
| T-gauss_w1.0_N300_s1.0 | 29.49 ± 0.96 | 61.92 ± 0.84 | 39.93 ± 0.89 | 49.85 ± 0.56 | -0.45 | 3/5 | 0.688 / 0.812 | [-2.20, +1.37] |
| T-real-sim_w1.0_N300_s0.75 | 29.86 ± 0.95 | 62.45 ± 0.20 | 40.40 ± 0.88 | 49.03 ± 1.22 | +0.01 | 4/5 | 0.312 / 0.625 | [-1.99, +2.12] |
| alpha-mix_w1.0_N300_a0.1 | 30.54 ± 0.97 | 62.00 ± 0.33 | 40.91 ± 0.89 | 49.14 ± 0.29 | +0.52 | 5/5 | 0.031 / 0.062 | [-0.10, +1.16] |

Mean ± std over seeds (each seed averaged over its sampling draws). With 5 seeds the smallest possible Wilcoxon p is 0.031 one-sided and 0.062 two-sided.
Bootstrap CI resamples seen and unseen classes (per-class accuracy averaged over seeds and draws).
