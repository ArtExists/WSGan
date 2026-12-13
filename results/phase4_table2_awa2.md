# Phase 4 Table 2 rows: AWA2 (test split, 5 seeds, 3 sampling draws per seed)

| method | U | S | H | ZSL | dH vs T-noise | seeds better | Wilcoxon p (greater / two-sided) | dH 95% CI (classes) |
|---|---|---|---|---|---|---|---|---|
| T-noise_w0.0_N3000_s1.0 | 26.40 ± 1.02 | 84.54 ± 0.32 | 40.22 ± 1.22 | 46.32 ± 0.78 | — | — | — | — |
| T-real_w0.0_N3000_s2.0 | 29.24 ± 1.03 | 84.29 ± 0.24 | 43.41 ± 1.11 | 49.00 ± 0.89 | +3.19 | 5/5 | 0.031 / 0.062 | [+1.25, +5.66] |
| T-gauss_w0.0_N3000_s2.0 | 27.78 ± 1.32 | 84.30 ± 0.38 | 41.76 ± 1.50 | 47.25 ± 1.48 | +1.55 | 5/5 | 0.031 / 0.062 | [-0.76, +4.48] |
| T-real-sim_w0.0_N3000_s2.0 | 30.25 ± 1.15 | 84.47 ± 0.33 | 44.53 ± 1.22 | 50.05 ± 0.65 | +4.32 | 5/5 | 0.031 / 0.062 | [+2.17, +6.85] |
| alpha-mix_w0.0_N3000_a0.5 | 27.58 ± 0.87 | 86.65 ± 0.31 | 41.82 ± 0.99 | 51.57 ± 0.74 | +1.61 | 5/5 | 0.031 / 0.062 | [-5.68, +6.93] |

Mean ± std over seeds (each seed averaged over its sampling draws). With 5 seeds the smallest possible Wilcoxon p is 0.031 one-sided and 0.062 two-sided.
Bootstrap CI resamples seen and unseen classes (per-class accuracy averaged over seeds and draws).
