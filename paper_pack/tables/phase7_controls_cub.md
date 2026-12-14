# Phase 7 controls: CUB (test split, 5 seeds, 3 sampling draws per seed)

Pre-registration: results/phase7_controls_prereg.md. Frozen setting of T-real: w=1.0, N=300, s=0.75. C3 handover t* = 940 (validation, commit a238c3d).

## 1. All five methods (H %, mean ± std over seeds; ΔH vs T-noise)

| method | U | S | H | ZSL | NFE | ΔH vs T-noise | seeds better | Wilcoxon p (greater / two-sided) | ΔH 95% CI (classes) |
|---|---|---|---|---|---|---|---|---|---|
| T-noise_w1.0_N300_s1.0 | 29.91 ± 0.69 | 62.20 ± 0.58 | 40.39 ± 0.67 | 48.37 ± 0.37 | 98.0 | — | — | — | — |
| T-real_w1.0_N300_s0.75 | 32.11 ± 0.87 | 61.13 ± 0.40 | 42.09 ± 0.80 | 49.50 ± 0.82 | 90.8 | +1.71 | 5/5 | 0.031 / 0.062 | [-0.50, +3.98] |
| T-rand-out_w1.0_N300_s0.75 | 28.56 ± 0.98 | 57.97 ± 0.72 | 38.25 ± 0.98 | 43.16 ± 1.26 | 90.8 | -2.13 | 0/5 | 1.000 / 0.062 | [-3.41, -0.81] |
| T-noise-th_w1.0_N300_s0.75 | 28.13 ± 0.41 | 62.56 ± 0.51 | 38.79 ± 0.36 | 47.87 ± 0.34 | 90.8 | -1.59 | 0/5 | 1.000 / 0.062 | [-2.57, -0.57] |
| T-real-fixed_w1.0_N300_t940 | 31.28 ± 0.31 | 61.90 ± 0.30 | 41.55 ± 0.30 | 50.29 ± 0.57 | 94.0 | +1.16 | 5/5 | 0.031 / 0.062 | [-0.55, +2.96] |

## 2. Primary comparisons (pre-registered; outcome label computed by code from the prereg rule)

| control | ΔH | mean ΔH | ΔH per seed | seeds better / worse | Wilcoxon p (one-sided greater / two-sided) | ΔH 95% CI (classes) | outcome |
|---|---|---|---|---|---|---|---|
| C1 | H(T-real) - H(T-rand-out) | +3.84 | +5.23, +3.10, +2.73, +3.77, +4.37 | 5/0 | 0.031 / 0.062 | [+1.60, +6.06] | **supported** |
| C2 | H(T-real) - H(T-noise-th) | +3.30 | +4.04, +2.96, +2.86, +3.80, +2.84 | 5/0 | 0.031 / 0.062 | [+0.73, +5.87] | **supported** |
| C3 | H(T-real, per-node s) - H(T-real-fixed, t*=940) | +0.54 | +1.05, -0.11, +0.06, +1.44, +0.28 | 4/1 | 0.094 / 0.188 | [-0.35, +1.51] | **partial** |

Pre-registered sentences:
- C1 (supported): "An unrelated seen feature at the same handover does worse: the relative matters."
- C2 (supported): "Pure noise started at the same step does worse: the relative's faint signal matters."
- C3 (partial): "Per-node split times add value over one tuned handover. Consistent in direction, not significant at class level."

Rule: supported = ΔH > 0 on ≥ 4/5 seeds and the class CI excludes 0; partial = ≥ 4/5 seeds, CI includes 0;
reversed (C3 only) = ΔH < 0 on ≥ 4/5 seeds and the CI excludes 0; otherwise not supported.
C1 and C2 are one-sided (ΔH > 0); C3 is two-sided. With 5 seeds the smallest Wilcoxon p is 0.031 one-sided
and 0.062 two-sided.

## 3. Secondary (descriptive only, no decision)

- Schedule effect H(T-noise-th) − H(T-noise): -1.59 (per seed -1.97, -2.41, -1.35, -1.57, -0.67; 0/5 seeds better; Wilcoxon two-sided p 0.062; class CI [-2.57, -0.57]).
- Each control vs T-noise: table 1.
- T-rand-out diagnostics (Phase 4 H4 definitions, N = 200 per class, mean over seeds):

| start | source-class capture | ancestor capture | diversity ratio |
|---|---|---|---|
| T-real | 0.391 | 0.593 | 0.719 |
| T-rand-out | 0.109 | 0.257 | 0.784 |

## 4. Checks

- Reruns vs Phase 3 (results/test_cub_seed*.json), largest |ΔH| over seeds and draws: T-noise 0.0000 H points; T-real 0.0000 H points. All Phase 7 comparisons use the reruns.
- T-rand-out root fallbacks per draw: 0.
- T-real, T-rand-out and T-noise-th had identical per-class t_h, t_start and NFE in every draw (asserted during the runs).
