# Phase 7 controls: AWA2 (test split, 5 seeds, 3 sampling draws per seed)

Pre-registration: results/phase7_controls_prereg.md. Frozen setting of T-real: w=0.0, N=3000, s=2.0. C3 handover t* = 960 (validation, commit a238c3d).

## 1. All five methods (H %, mean ± std over seeds; ΔH vs T-noise)

| method | U | S | H | ZSL | NFE | ΔH vs T-noise | seeds better | Wilcoxon p (greater / two-sided) | ΔH 95% CI (classes) |
|---|---|---|---|---|---|---|---|---|---|
| T-noise_w0.0_N3000_s1.0 | 26.40 ± 1.02 | 84.54 ± 0.32 | 40.22 ± 1.22 | 46.32 ± 0.78 | 49.0 | — | — | — | — |
| T-real_w0.0_N3000_s2.0 | 29.24 ± 1.03 | 84.29 ± 0.24 | 43.41 ± 1.11 | 49.00 ± 0.89 | 49.5 | +3.19 | 5/5 | 0.031 / 0.062 | [+1.25, +5.66] |
| T-rand-out_w0.0_N3000_s2.0 | 27.13 ± 0.95 | 84.09 ± 0.25 | 41.01 ± 1.10 | 45.95 ± 0.84 | 49.5 | +0.80 | 5/5 | 0.031 / 0.062 | [-0.51, +2.29] |
| T-noise-th_w0.0_N3000_s2.0 | 27.02 ± 1.00 | 84.23 ± 0.31 | 40.90 ± 1.19 | 46.15 ± 0.70 | 49.5 | +0.68 | 5/5 | 0.031 / 0.062 | [-0.01, +1.56] |
| T-real-fixed_w0.0_N3000_t960 | 30.57 ± 1.87 | 84.89 ± 0.29 | 44.92 ± 2.04 | 52.65 ± 1.61 | 48.0 | +4.70 | 5/5 | 0.031 / 0.062 | [+0.53, +9.97] |

## 2. Primary comparisons (pre-registered; outcome label computed by code from the prereg rule)

| control | ΔH | mean ΔH | ΔH per seed | seeds better / worse | Wilcoxon p (one-sided greater / two-sided) | ΔH 95% CI (classes) | outcome |
|---|---|---|---|---|---|---|---|
| C1 | H(T-real) - H(T-rand-out) | +2.39 | +1.84, +2.74, +2.62, +2.10, +2.66 | 5/0 | 0.031 / 0.062 | [+0.65, +5.14] | **supported** |
| C2 | H(T-real) - H(T-noise-th) | +2.51 | +2.06, +2.34, +3.30, +2.62, +2.23 | 5/0 | 0.031 / 0.062 | [+0.86, +4.81] | **supported** |
| C3 | H(T-real, per-node s) - H(T-real-fixed, t*=960) | -1.51 | +0.17, -1.53, -1.84, -2.64, -1.73 | 1/4 | 0.969 / 0.125 | [-4.68, +1.67] | **not supported** |

Pre-registered sentences:
- C1 (supported): "An unrelated seen feature at the same handover does worse: the relative matters."
- C2 (supported): "Pure noise started at the same step does worse: the relative's faint signal matters."
- C3 (not supported): "A single validation-tuned handover does as well; split times guide the handover range but per-class timing is not shown to matter."

Rule: supported = ΔH > 0 on ≥ 4/5 seeds and the class CI excludes 0; partial = ≥ 4/5 seeds, CI includes 0;
reversed (C3 only) = ΔH < 0 on ≥ 4/5 seeds and the CI excludes 0; otherwise not supported.
C1 and C2 are one-sided (ΔH > 0); C3 is two-sided. With 5 seeds the smallest Wilcoxon p is 0.031 one-sided
and 0.062 two-sided.

## 3. Secondary (descriptive only, no decision)

- Schedule effect H(T-noise-th) − H(T-noise): +0.68 (per seed +0.40, +0.64, +0.89, +0.66, +0.81; 5/5 seeds better; Wilcoxon two-sided p 0.062; class CI [-0.01, +1.56]).
- Each control vs T-noise: table 1.
- T-rand-out diagnostics (Phase 4 H4 definitions, N = 200 per class, mean over seeds):

| start | source-class capture | ancestor capture | diversity ratio |
|---|---|---|---|
| T-real | 0.166 | 0.437 | 0.789 |
| T-rand-out | 0.040 | 0.390 | 0.798 |

## 4. Checks

- Reruns vs Phase 3 (results/test_awa2_seed*.json), largest |ΔH| over seeds and draws: T-noise 0.0000 H points; T-real 0.0000 H points. All Phase 7 comparisons use the reruns.
- T-rand-out root fallbacks per draw: 1 (unseen class bat (index 29); that class uses the T-real pool S(root)).
- T-real, T-rand-out and T-noise-th had identical per-class t_h, t_start and NFE in every draw (asserted during the runs).
