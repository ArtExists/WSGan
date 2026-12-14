# Phase 7 pre-registration: three controls for "Seen Trunk, Unseen Branch" (sampling only, ResNet-101)

Status: written and committed before any Phase 7 evaluation, validation included. Branch `phase7`.
Pre-registration commit: ff3f549, amended by ffa8b87 before any run (see Commits at the bottom).
Code (control trunks and tests) is in the commit before this one.

## What the controls test
T-real (warm start from a noised seen relative) beats T-noise. Its best handover is late. Each control changes
exactly one thing. Everything else is identical: same trained denoiser per seed, same w, N and DDIM step count,
same sampling seeds, same classifier seed.

| Control | New start | Same as T-real except | Question |
|---|---|---|---|
| C1 | **T-rand-out** | x0 from seen classes **outside** the ancestor's subtree | Does the hierarchy (the relative) matter? |
| C2 | **T-noise-th** | x_{t_h} ~ N(0, I): no feature, same t_h, same step grid | Does the relative's signal matter, or only the shorter, shifted schedule? |
| C3 | **T-real-fixed** | one handover t\* for every unseen class, tuned on validation | Do per-node split times matter, or would one global handover do? |

### Definitions (as implemented in `src/generate.py`)
- **T-rand-out:**
  - t_h is computed exactly as for T-real (same E-cls t_a, same s).
  - x0 is drawn uniformly from the pooled seen training features whose class is not in
    `tree.seen_descendants(ancestor)`, forward-noised to t_h, with t_start = t_h.
  - If the ancestor is the root, no outside class exists. The class then uses the T-real pool, S(root), and is
    flagged `fallback_root`.
- **T-noise-th:**
  - x_{t_h} ~ N(0, I) with t_start = T-real's per-class t_h.
  - `ddim_sample` builds its step grid from t_start, so the grid and the NFE equal T-real's.
- **T-real-fixed:** T-real with `t_override = t*`, the same absolute handover for every unseen class.

### Frozen settings
These come from `configs/{cub,awa2}_test_phase3.yaml` and do not change.

| | w | N per class | T-real s |
|---|---|---|---|
| CUB | 1.0 | 300 | 0.75 |
| AWA2 | 0.0 | 3000 | 2.0 |

- T-rand-out and T-noise-th use T-real's s, so every unseen class gets exactly T-real's t_h.
- The classifier and statistics are as in Phases 3 and 4: linear softmax for 60 epochs, classifier seed k, sampling
  seeds 1000·k + 100 + r for r = 0, 1, 2.

### Facts known before any run
These are computed from the trees, splits and existing split-time files. No model was used.

| Split | Root-ancestor classes | T-real per-class t_h | Per-class E-cls t_a |
|---|---|---|---|
| CUB test | none | 773–963, median 923, 6 distinct | median 942 |
| CUB val | 086.Pacific_Loon | 685–997, median 923, 8 distinct | **median 942** |
| AWA2 test | bat | 986–993, median 988, 3 distinct | median 976.5 |
| AWA2 val | mole, rabbit | 958–990, median 990, 3 distinct | **median 981** |

- On test, T-rand-out therefore has 0 root fallbacks on CUB and 1 on AWA2 (bat).
- The validation root classes do not matter for C3, which uses T-real only.

## C3: fixed-t\* selection rule (validation only)
- **Setup:**
  - validation checkpoint, seed 0, config `configs/{ds}_val_phase3.yaml`;
  - the frozen **test** w and N of each dataset;
  - T-real with one absolute handover for all validation unseen classes.
- **Grid:** t ∈ {900, 920, 940, 950, 960, 970, 980, 990, 995} (995 added by amendment 1, before any run). That is 9 points × 3 draws = 27 evaluations per dataset, plus the per-node reference.
- **Draws:** 3 sampling draws per t, with sampling seeds 100, 101, 102 and classifier seed 0. Score each t by mean
  validation H.
- **t\* = argmax.** If several grid points lie within 0.10 H of the best, take the one closest to the median
  per-class E-cls split time on validation (CUB 942, AWA2 981). If two are equally close, take the later t.
- **Reference only:** T-real with the per-node rule (frozen s) is also evaluated on the same 3 draws. It is not used
  to choose t\*.
- t\* is written into `configs/{ds}_test_phase7.yaml` and committed before any test run.

## Primary comparisons (test, paired over seeds 0–4, 3 draws per seed averaged)
| Control | ΔH | Alternative |
|---|---|---|
| C1 | H(T-real) − H(T-rand-out) | one-sided, ΔH > 0 |
| C2 | H(T-real) − H(T-noise-th) | one-sided, ΔH > 0 |
| C3 | H(T-real, per-node s) − H(T-real-fixed, t\*) | two-sided |

- **Statistics:** seeds better (ΔH > 0 per seed); Wilcoxon signed-rank over seeds, one-sided and two-sided; 95%
  bootstrap CI of ΔH over classes (2000 resamples of seen and unseen classes, per-class accuracy averaged over
  seeds and draws). These are the same as Table 2.
- **Which rerun to use:** T-noise and T-real are rerun in Phase 7. If the rerun H differs from
  `results/test_{ds}_seed{k}.json` in any (seed, draw), every Phase 7 comparison uses the rerun values, and the
  largest difference is reported.

## Decision rules
The rules use seed counts and class CIs, because with 5 seeds the smallest two-sided p is 0.062. Code computes the
label.
- **Supported:** ΔH > 0 on at least 4 of 5 seeds **and** the 95% class-bootstrap CI excludes 0.
- **Partial:** ΔH > 0 on at least 4 of 5 seeds, and the CI includes 0.
- **Reversed (C3 only):** ΔH < 0 on at least 4 of 5 seeds and the CI excludes 0.
- **Not supported:** everything else.

## Wording fixed in advance
| Control | Outcome | Sentence |
|---|---|---|
| C1 | Supported | "An unrelated seen feature at the same handover does worse: the relative matters." |
| C1 | Not supported | "At this handover any real seen feature works as well; the gain does not need the hierarchy." |
| C2 | Supported | "Pure noise started at the same step does worse: the relative's faint signal matters." |
| C2 | Not supported | "The gain is explained by the shorter, shifted sampling schedule, not by the relative." |
| C3 | Supported | "Per-node split times add value over one tuned handover." |
| C3 | Not supported | "A single validation-tuned handover does as well; split times guide the handover range but per-class timing is not shown to matter." |
| C3 | Reversed | "One global handover is better." |

For a partial outcome, use the supported sentence followed by "consistent in direction, not significant at class
level".

## Secondary results (descriptive only, no decision)
- **Schedule effect:** H(T-noise-th) − H(T-noise), two-sided.
- **Each control vs T-noise.**
- **T-rand-out diagnostics** at the frozen setting: source-class capture, ancestor capture and diversity ratio.
  These use the Phase 4 H4 definitions (`scripts/phase4_gpu.py::h4_diagnostics`, N = 200).

## Caveats stated in advance
- **AWA2 C3 is a weak test of per-class timing.** T-real's test handovers per class (count) are 986 (5), 990 (4)
  and 993 (1). Per-node and single-handover sampling therefore differ little. With 995 in the grid, every AWA2 test
  handover lies inside the grid's range. A "not supported" C3 on AWA2 still says little about per-class timing.
- **CUB per-node handovers fall partly outside the grid.** The values per class (count) are 773 (1), 840 (3),
  888 (13), 923 (22), 947 (8) and 963 (3). The four classes at 773 and 840 lie below the grid's bottom (900), so
  for those classes C3 also tests an earlier handover than any grid point.
- **Partial C1 fallback on AWA2.** The root class (bat) gets the T-real pool, so C1 compares 9 of AWA2's 10 unseen
  classes. The fallback count is reported.
- **Unchanged from earlier phases:** 5 seeds, inductive, ResNet-101 xlsa17 v2.0 features only. Out of scope:
  ce_ce features, SUN, and any change to T-noise, T-real or T-gauss. Unit test 5 shows those four trunks are
  bit-identical to the pre-Phase-7 code.

## Implementation notes (deviations from the plan text)
- **File location:** this file lives in `results/`, next to the Phase 5 and 6 pre-registrations. The repo has no
  root `context/` folder; the paper pack copies it into `context/`.
- **Per-sample sources:** `info["src_y"]` holds the source class of every sample in memory. The per-class JSON
  stores counts per source class, which is equivalent for every check and smaller.
- **Fixed handover:** `t_abs` is exposed through `Ctx.synth` in `scripts/phase4_gpu.py`. The default is None,
  which keeps the old behaviour.

## Amendment 1 (before any Phase 7 evaluation, at the user's request)
- 995 is added to the t\* grid, so the grid now covers AWA2's highest per-node test handover (993).
- Nothing else changes: the selection rule, the tie-break, the draws, the comparisons, the decision rules and the
  wording are as in ff3f549.

## Commits
- Pre-registration commit: ff3f549 ("phase7: pre-registration"). Code commit: 090fc46.
- Amendment 1 commit: ffa8b87 (t = 995 added to the grid).
- Step 3 t\* freeze commit: a238c3d ("phase7: freeze t* from validation"): CUB t\* = 940, AWA2 t\* = 960.
  Validation runs used code 491d0d3. The first launch (fa7a562) stopped at its unit test before any evaluation:
  the old regression test compared tensors saved on Windows and failed on Linux.
