# Paper pack: "Seen Trunk, Unseen Branch" (results through Phase 4 + Phase 5 ZeroDiff pilot + Phase 6 strong features + Phase 7 controls, 2026-12-15)

This folder is everything needed to write the paper from the results we have so far. Read this file
first; it points to every table, figure and data file. Phase 5 (ZeroDiff) is a pre-registered pilot with a
negative result (Section 4b). Phase 6 reruns our generator on fine-tuned features (Section 4c).
SUN is **not** in here.

## 0. Rules for whoever writes from this pack

- **Every number must come from a file in this pack.** Do not round differently, extrapolate, or invent
  results, baselines, citations or URLs. If a number is needed and isn't here, write `[TODO: ...]`.
- **Published numbers of other methods are not verified** (Section 8). Each must be checked against its
  source paper before it appears in the paper.
- **Inductive only.** All tuning used validation classes split from the seen classes. Test settings were
  frozen in git (commit 2272f94) before any test-class evaluation. Transductive methods (HGAN, ZeroDiff++)
  must sit in a separately labelled block, never in the main table.
- Report negative and partial results honestly (Section 5). They are part of the contribution.

## 1. The idea in one paragraph

Diffusion models settle coarse class identity before fine identity. At high noise, sibling classes can't
be told apart. So for an unseen class u, the noised features of its **seen relatives** in a class tree are
already a valid starting point for u's samples above the noise level where those relatives split. Method:
for each unseen class, find its deepest tree ancestor a with seen descendants, take a seen-descendant
feature, forward-noise it to a handover time t_h near a's measured split time t_a, then run the
attribute-conditioned reverse diffusion from t_h to 0 using u's attributes. Train the usual GZSL
classifier on real seen features plus these synthetic unseen features. The baseline (same model) starts
from pure noise. The setting is fully inductive. Full original brief: `context/PLAN.md`.

**Claims as planned** (PLAN Section 1): (1) diffusion time replaces HGAN's tuned mixing weight α as the
handover axis, with the handover predicted from a measured split time; (2) the trunk is real noised seen
data; (3) fully inductive; (4) testable predictions H2–H5.

**What the results actually support** (Section 4): claims 2 and 3 hold, and the warm start beats both pure
noise and a tuned α-mix. Claim 1 is weakened: the best handover is late (little of the relative's signal
survives), split times are late and nearly simultaneous rather than coarse-to-fine, and the depth
prediction (H3) fails as stated. A defensible headline is: *"a late, faint seen-relative prior improves
diffusion GZSL; handing over earlier leaks the relative's identity, and the right relative depends on
dataset granularity."*

## 2. Setup (all values from the frozen configs in `context/configs/`)

**Data.** xlsa17 Proposed Splits **v2.0**, ResNet-101 2048-d features (`context/DATA_VERSIONS.md`).
CUB: 150 seen / 50 unseen at test; AWA2: 40 seen / 10 unseen at test. Validation: `train_loc` seen vs
`val_loc` unseen (CUB 100/50, AWA2 27/13), with a fixed stratified 20% of each `train_loc` class held out
as seen-validation images (seed 12345). Features: L2-normalised, then standardised per dimension with
seen-train statistics only.

**Class trees** (`context/trees/`): CUB from Chen et al. (ACM MM 2018), 13 orders, 37 families,
122 genera, 200 species. AWA2 built from biological taxonomy (order → family → genus → species):
10 orders, 27 families, 40 genera, 50 species (user-approved; per-class provenance in
`awa2_provenance.csv`). Note: PLAN quoted HGAN's AWA2 tree as 10 orders / 25 genera; ours differs.
Depth of each test unseen class's nearest seen ancestor — CUB: order 4, family 17, genus 29;
AWA2: root 1, order 3, family 5, genus 1.

**Generator.** MLP ε-predictor, 4 residual blocks, width 1024, sinusoidal time embedding (128-d),
2-layer attribute embedding (256-d), SiLU, LayerNorm. Cosine schedule, T = 1000, DDIM 50 steps (η = 0),
classifier-free guidance (attribute dropout p = 0.1). AdamW lr 1e-4, wd 1e-4, batch 512, EMA 0.999.
Trained on seen classes only: CUB 800 epochs, AWA2 1200 epochs (epoch count picked on validation H).

**Trunks** (how x_{t_h} is drawn for unseen class u with ancestor a):
- **T-noise** (baseline): x_T ~ N(0, I), full reverse process.
- **T-real**: a random seen-descendant feature of a, forward-noised to t_h.
- **T-real-sim** (ablation): the seen descendant class whose attributes are most similar (cosine) to u's.
- **T-gauss**: Gaussian fitted to a's seen descendants (Ledoit-Wolf covariance), noised to t_h.
- **α-mix** (HGAN-style baseline inside our generator): x = (1−α)·x_child + α·x_parent, where x_child is
  the T-noise sample for u and x_parent is a T-noise sample conditioned on the mean attribute vector of
  a's seen descendants. α tuned on validation. Costs 2× the network evaluations.

**Handover.** t_h = t_a scaled on the log-SNR axis by s (λ_h = λ_a − 2 log s; s > 1 = more noise).
t_a from **E-cls**: a model-free logistic probe on forward-noised seen features ("which child?");
t_a = smallest t from which balanced accuracy stays ≤ chance + δ (δ = 0.05). **E-com** (committor, uses the
model) was run on validation only.

**Classifier and metrics.** Softmax linear classifier on real seen + N synthetic features per unseen class
(60 epochs, lr 1e-3, batch 256, wd 1e-4). GZSL U, S, H (per-class mean accuracy) and ZSL top-1.

**Frozen test settings (chosen on validation):**
| | w (guidance) | N per class | T-real s | T-gauss s | α (α-mix) |
|---|---|---|---|---|---|
| CUB | 1.0 | 300 | 0.75 | 1.0 | 0.1 |
| AWA2 | 0.0 | 3000 | 2.0 | 2.0 | 0.5 |

**Statistics.** 5 training seeds (0–4) on trainval, 3 sampling draws per seed (averaged). Every method
shares the paired classifier seed and sampling seeds with T-noise. Mean ± std over seeds; one-sided and
two-sided Wilcoxon signed-rank over seeds (with 5 seeds the minimum p is 0.031 one-sided, 0.062
two-sided); 95% bootstrap CI over classes (2000 resamples of seen and unseen classes).

**Compute.** Kaggle T4. NFE per sample (CFG counts 2 per step): CUB T-noise 98, T-real 91, T-gauss 93;
AWA2 49 / 50 / 50. About 19–26 s per (seed, draw) end to end. `tables/phase4_compute.md`.

## 3. Main results (test split; `data/main_results_test.csv`, `tables/phase4_table2_*.md`)

| Dataset | Method | U | S | H | ZSL | ΔH vs T-noise | Seeds better | Wilcoxon p (1-/2-sided) | ΔH 95% CI (classes) |
|---|---|---|---|---|---|---|---|---|---|
| CUB | T-noise | 29.91 | 62.20 | 40.39 ± 0.67 | 48.37 | — | — | — | — |
| CUB | **T-real** | 32.11 | 61.13 | **42.09 ± 0.80** | 49.50 | **+1.71** | 5/5 | 0.031 / 0.062 | [−0.50, +3.98] |
| CUB | T-gauss | 29.49 | 61.92 | 39.93 ± 0.89 | 49.85 | −0.45 | 3/5 | 0.688 / 0.812 | [−2.20, +1.37] |
| CUB | T-real-sim | 29.86 | 62.45 | 40.40 ± 0.88 | 49.03 | +0.01 | 4/5 | 0.312 / 0.625 | [−1.99, +2.12] |
| CUB | α-mix (α=0.1) | 30.54 | 62.00 | 40.91 ± 0.89 | 49.14 | +0.52 | 5/5 | 0.031 / 0.062 | [−0.10, +1.16] |
| AWA2 | T-noise | 26.40 | 84.54 | 40.22 ± 1.22 | 46.32 | — | — | — | — |
| AWA2 | T-real | 29.24 | 84.29 | 43.41 ± 1.11 | 49.00 | +3.19 | 5/5 | 0.031 / 0.062 | [+1.25, +5.66] |
| AWA2 | T-gauss | 27.78 | 84.30 | 41.76 ± 1.50 | 47.25 | +1.55 | 5/5 | 0.031 / 0.062 | [−0.76, +4.48] |
| AWA2 | **T-real-sim** | 30.25 | 84.47 | **44.53 ± 1.22** | 50.05 | **+4.32** | 5/5 | 0.031 / 0.062 | [+2.17, +6.85] |
| AWA2 | α-mix (α=0.5) | 27.58 | 86.65 | 41.82 ± 0.99 | 51.57 | +1.61 | 5/5 | 0.031 / 0.062 | [−5.68, +6.93] |

Per-seed H: `data/per_seed_H_test.csv`. Gains come from unseen accuracy U; S is flat or slightly lower,
except α-mix on AWA2, which mostly raises S.

## 4. Findings by hypothesis

**H5 — toy model (Phase 1, `context/phase1_fixes.md`, figures `Fig2*`).** 3-level hierarchical Gaussian
mixture in d = 64, exact score available. Converged learned MLP, 10 seeds: T-noise W2 0.7787 ± 0.0979,
best T-real 0.7335 ± 0.0968, best T-gauss 0.7358 ± 0.0946. The W2 argmin over handover sits close to the
E-cls split (offset +0.03 log-SNR for T-real, +0.70 for T-gauss; 95% CIs cover 0) and to the analytic split.
E-com (k = 32, 29/32) is off by +3.3 to +4.0 log-SNR (too little noise). Important caveat: with a
400-epoch (under-trained) denoiser the warm-start gain was 0.6675 W2; about 93% of it vanished at
convergence (0.0480), i.e. much of an apparent warm-start gain can come from a weak T-noise model at high
noise. Leakage: T-real sibling capture falls from 0.953 (late handover) to ~0.50; T-gauss stays at
chance (~0.50) everywhere. Non-Gaussian variants (anisotropic, Student-t) show the same leakage gap; on
Student-t warm starts help more (OT-W2 2.551 → 2.269).

**H1 — main comparison: supported, modest.** T-real beats T-noise on every seed of both datasets
(+1.71 CUB, +3.19 AWA2). Class-level CI excludes 0 on AWA2, not on CUB. Kill criterion not triggered.

**H2 — handover timing: partly supported** (validation, `Fig3_*`, `data/validation_sweep_all_settings.csv`).
H vs absolute handover t (grid 100…980, w = 1, N = 300, seed 0) is single-peaked; peak at t = 950
(CUB T-real 45.02, T-gauss 44.25; AWA2 T-real 47.59) or 980 (AWA2 T-gauss 46.36). Handing over at
t ≤ 850 is at or below pure noise, with ancestor capture near 1.0. The peak lies inside the band of E-cls
split times, but at the **late end of the grid**, and the split-time band is narrow, so "the predicted
handover lands at the optimum" is weakly tested. On AWA2 the chosen s = 2.0 gives t_h = 986–990
(√ᾱ ≈ 0.016–0.022 vs 0.003 at t = T): only a faint trace of the relative survives.

**Split times** (`data/split_times_by_node.csv`, `Fig3b_*`). E-cls on trainval features (nodes used by test
unseen classes): CUB t = 827–972 (log-SNR −6.26 to −2.57), AWA2 t = 972–987 (−7.80 to −6.26).
Mean E-cls t by level, CUB: root 942, order 951, family 936, genus 917. **No coarse-to-fine ordering**:
classes separate late and nearly simultaneously. E-com on validation: CUB 892–965, AWA2 939.
(Note: `context/phase3_gate.md` says CUB 879–972; the per-node file gives 827–972 including all genus
nodes. Use the CSV.)

**H3 — gain grows with depth: not supported as stated** (`tables/phase4_h3.md`, `Fig4`).
| Dataset | Level | n | T-real mean gain (pp) [95% CI] | classes gaining |
|---|---|---|---|---|
| CUB | order | 4 | +0.23 [−1.69, +1.97] | 2/4 |
| CUB | family | 17 | **+7.11 [+2.04, +12.74]** | 13/17 |
| CUB | genus | 29 | −0.41 [−3.09, +2.11] | 17/29 |
| AWA2 | order | 3 | +0.95 [−0.59, +3.35] | 2/3 |
| AWA2 | family | 5 | **+4.64 [+2.22, +7.40]** | 5/5 |
Spearman depth vs gain: CUB ρ = −0.18 (p = 0.216); AWA2 ρ = +0.56 (p = 0.094, n = 10). The gain
concentrates at **family** depth; on CUB the closest (genus-level) relatives give nothing.

**H4 — leakage: supported** (`Fig5_*`, `data/h4_leakage_diversity_test.csv`). Sibling capture (share of
samples a seen-only classifier assigns to the trunk's source class) rises steeply as handover moves
earlier, to ~0.98 at t = 500 on both datasets. At the frozen settings (mean of 5 seeds):
| Dataset | Trunk | sibling capture | ancestor capture | diversity (synthetic/real unseen trace) |
|---|---|---|---|---|
| CUB | T-noise | — | 0.335 | 0.699 |
| CUB | T-real | 0.391 | 0.593 | 0.719 |
| CUB | T-real-sim | 0.512 | 0.626 | 0.692 |
| CUB | T-gauss | — | 0.512 | 0.633 |
| AWA2 | T-noise | — | 0.398 | 0.758 |
| AWA2 | T-real | 0.166 | 0.437 | 0.789 |
| AWA2 | T-real-sim | 0.226 | 0.448 | 0.787 |
| AWA2 | T-gauss | — | 0.437 | 0.788 |
T-gauss lowers ancestor capture only slightly and has the lowest diversity on CUB. The planned "T-gauss
removes leakage at some fidelity cost" holds in the toy but not clearly on real features (T-gauss is
worse than T-real on CUB test H).

**H3 × H4 link** (`tables/phase4_h3h4.md`, `Fig6`, `data/per_class_gain_depth_leakage_test.csv`).
CUB T-real sibling capture by level: order 0.150, family 0.325, genus 0.463 (gain +0.23 / +7.11 / −0.41).
T-real-sim raises sibling capture at every level (0.360 / 0.438 / 0.577) and loses the CUB gain. This fits
"close relatives leak". But per class, sibling capture vs gain is weak: CUB ρ = −0.15 (p = 0.292, n = 50),
AWA2 ρ = +0.32 (p = 0.365, n = 10). **Group-level pattern, not a demonstrated per-class mechanism.**

**Dataset granularity.** On coarse AWA2 the most attribute-similar seen class is the best trunk
(T-real-sim +4.32); on fine-grained CUB it leaks and gives nothing (+0.01), and a random relative under the
ancestor is better (+1.71).

**α-mix (answer to "this is HGAN with diffusion").** α tuned on validation: CUB curve
0.0 42.15, **0.1 42.88**, 0.2 42.85, 0.3 42.70, 0.5 40.50; AWA2 grid widened to 0.9 after 0.5 hit the
grid edge: 0.0 43.15, 0.1 43.92, 0.2 44.99, 0.3 45.64, **0.5 46.51**, 0.6 46.22, 0.7 44.16, 0.8 39.69,
0.9 32.70 (`data/alpha_mix_validation_curve.csv`). Both optima are interior. On test the timed warm start
beats tuned α-mix on both datasets (CUB +1.71 vs +0.52; AWA2 +3.19 vs +1.61), at half the NFE. A rerun
reproduced the AWA2 α-mix test rows exactly.

**Robustness (validation, `tables/phase4_val_ablation.md`).** Best validation H at each guidance scale and
each N (max over other settings, seed 0): **T-real** beats T-noise at every w ∈ {0, 1, 2, 4} and every N
tried, on both datasets. T-gauss does not always: it is below T-noise at CUB N = 100 (38.34 vs 38.86),
AWA2 w = 2 (29.65 vs 29.66) and AWA2 N = 3000 (46.29 vs 47.06).

## 4b. Phase 5: warm start on ZeroDiff (pre-registered pilot, negative result)

Files: `tables/phase5_zerodiff_pilot.md`, `data/zerodiff_pilot_test.csv`, `data/raw/zerodiff_*_pilot_seed0.json`,
`context/phase5_pilot_prereg.md` (written and committed before the runs), `context/phase5_pilot.md` (outcome),
`context/phase5_zerodiff_notes.md` (integration notes).

**Setup.** Official ZeroDiff code (github.com/FouriYe/ZeroDiff_ICLR25, commit f34750d) with its official
hyper-parameters and the authors' fine-tuned features, trained 30 + 30 epochs (DRG then DFG), final-epoch
checkpoints, training seed 0. ZeroDiff samples in one step from the last of its 4 noise levels. From the
same trained model we generate unseen features with ZeroDiff's default start (T-noise, x_4 ~ N(0, I)) and
with our warm start (x_k = sqrt(abar_k) x_rel + sqrt(1 - abar_k) eps, x_rel a seen feature under the deepest
seen ancestor, k predicted by E-cls on trainval features). 3 paired draws (same noise and classifier seed for
every method). Classifier: ZeroDiff's own GZSL softmax classifier; primary H at its final epoch.

**Result (test H, mean of 3 draws).** CUB: T-noise 78.88, T-real_kpred 78.84, ΔH −0.04 (per draw −0.08,
−0.09, +0.05). AWA2: T-noise 65.87, T-real_kpred 66.12, ΔH +0.25 (per draw +0.14, +0.19, +0.41). Fixed levels:
CUB k4 −0.00, k3 −0.02; AWA2 k4 −0.02, k3 +0.16. The pre-registered rule (continue only if ΔH >= +1.0 with
all 3 draws positive) was not met, so full-length ZeroDiff training was not run.

**Predicted handover levels.** CUB: k = 2 for 29 unseen classes, 3 for 14, 4 for 7. AWA2: k = 3 for 6, 2 for 4.
At k = 2 the warm start keeps sqrt(abar) = 0.28 of the seen relative, so the generator's input clearly
differed from noise, yet H barely moved.

**How to write it.** A scope limit, not a failure of the main result: the warm start helps a 1000-step
denoiser sampled with 50 DDIM steps (Section 3), but not a one-step, strongly conditioned generator
(ZeroDiff conditions on class semantics and a contrastive representation). Our explanation, that ZeroDiff's
output depends little on its noisy input, is a **hypothesis, not tested**. One training seed and a short
schedule: a feasibility check, not a main-table result. Report in the appendix, with the pre-registration.

**Side observations (do not over-claim).**
- After only 30 + 30 epochs ZeroDiff reaches final-epoch H 78.88 on CUB (published 81.6, selected on test).
- On AWA2 the final-epoch H (65.87) is far below the best classifier epoch (76.26, mean of 3 draws): ZeroDiff's
  AWA2 numbers depend strongly on picking the classifier epoch on test.
- The released code did not run as published: four crash bugs (a class attribute read from the wrong
  object, a variable used before assignment, a checkpoint key mismatch, NumPy `.copy()` on torch tensors),
  plus a folder name clash with the `datasets` package. Its own evaluation (about 20 classifiers per
  evaluation) grew host RAM past 32 GB on Kaggle. All fixes are in `scripts/zerodiff/patch_zerodiff.py` and
  leave training unchanged. State these neutrally; do not speculate on how the published numbers were made.
- Cost measured on a Kaggle T4: full 300 + 300-epoch training is about 8 GPU-hours per seed on CUB and 16 on
  AWA2 (`results/logs/log_phase5_*_timing.txt` in the repo).

## 4c. Phase 6: our generator on fine-tuned (strong) features (pre-registered, test)

Source: `context/phase6_strong_features_plan.md` (frozen before any run), `context/phase6_strong_features.md`,
`tables/phase4_table2_{cub,awa2}_ft.md`, `data/strong_features_test.csv`, `data/per_seed_H_test_ft.csv`.

- **Question:** does the warm start still help when the same generator works on stronger features? This answers
  the objection "it only helps a weak model".
- **One change:** the visual features are ZeroDiff's `ce_ce.mat` (ResNet-101 fine-tuned on trainval images only).
  Every other setting is frozen from the res101 validation runs. There was no re-tuning, because validation is
  leaked by the trainval fine-tuning. E-cls split times were recomputed (model-free, seen classes only).
- **Design:** 5 seeds × 3 draws, with the same statistics as Table 2.

| Dataset | Features | T-noise H | T-real H | ΔH | Seeds better | ΔH 95% CI (classes) |
|---|---|---|---|---|---|---|
| CUB | res101 | 40.39 | 42.09 | +1.71 | 5/5 | [-0.50, +3.98] |
| CUB | ce_ce | 53.95 | 56.96 | +3.01 | 5/5 | [-0.34, +6.51] |
| AWA2 | res101 | 40.22 | 43.41 | +3.19 | 5/5 | [+1.25, +5.66] |
| AWA2 | ce_ce | 25.79 | 34.49 | +8.70 | 5/5 | [+5.33, +12.35] |

Wilcoxon p is 0.031 one-sided and 0.062 two-sided in every row (5/5 seeds).

**Reading under the pre-registered rule.** The rule says "the gain survives strong features" if the primary
CI excludes 0.
- **CUB: not met.** The base model is much stronger here (H 53.95 vs 40.39), and ΔH is positive on every seed
  and larger than with res101. The CI still includes 0, so report this as a limitation. Phrase it as "the gain
  persists in direction and size, not significant at class level", never as "survives".
- **AWA2: met, but only with its caveat.** The base model collapsed under the frozen settings: H fell from
  40.22 to 25.79, as U fell from 26.40 to 15.06 while S rose to 90.60. The +8.70 is mostly the warm start
  repairing a badly configured baseline. It is **not** evidence about a strong base model, and must not be
  presented as such.

**Secondary results (vs T-noise):**

| Method | CUB ΔH (CI) | AWA2 ΔH (CI) |
|---|---|---|
| T-gauss | +3.87 [+1.04, +7.01] | +10.23 [+6.52, +13.81] |
| T-real-sim | +3.07 [-0.27, +6.45] | +9.62 [+7.08, +12.41] |
| α-mix | -0.51 [-1.36, +0.39], 1/5 seeds | +0.62 [-3.84, +5.41], 1/5 seeds |

- On CUB, T-gauss is the only CI that excludes 0, but it is a secondary comparison. With res101 it was -0.45
  on CUB, so the ordering of trunk variants is not stable across features.
- The train-time α-mix gives nothing on these features. The sampling-time warm start does.

**Caveats:**
- The features are fine-tuned on trainval images. The test is inductive (no test images, no unseen classes),
  which is the same assumption as ZeroDiff's.
- Our attributes are not ZeroDiff's: CUB uses 312-d attributes, not 1024-d text embeddings. These H values are
  not comparable with ZeroDiff's published numbers.

## 4d. Phase 7 controls (pre-registered, test)

Source: `context/phase7_controls_prereg.md` (pre-registration ff3f549, amendment ffa8b87, t\* frozen in a238c3d,
all before any test run), `tables/phase7_controls_{cub,awa2}.md`, `data/controls_test.csv`,
`data/per_seed_H_controls.csv`, `data/fixed_t_validation.csv`.

- **Design:** three sampling-only controls on the res101 models, each changing exactly one thing about T-real at the
  frozen setting. Same trained denoiser per seed, same w, N, step count, sampling seeds and classifier seed.
  5 seeds × 3 draws, same statistics as Table 2.
  - **C1, T-rand-out:** x0 from seen classes outside the ancestor's subtree, same t_h as T-real.
  - **C2, T-noise-th:** x_{t_h} ~ N(0, I), same t_h and same step grid (same NFE) as T-real.
  - **C3, T-real-fixed:** one handover t\* for every unseen class, chosen on validation (CUB t\* = 940,
    AWA2 t\* = 960).
- **Checks:** the T-noise and T-real reruns reproduce Phase 3 exactly (largest |ΔH| 0.0000 on both datasets), so
  the Table 2 numbers stand. T-real, T-rand-out and T-noise-th had identical per-class t_h and NFE in every draw.

| Dataset | T-noise H | T-real H | T-rand-out H | T-noise-th H | T-real-fixed H |
|---|---|---|---|---|---|
| CUB | 40.39 | 42.09 | 38.25 | 38.79 | 41.55 (t\* = 940) |
| AWA2 | 40.22 | 43.41 | 41.01 | 40.90 | 44.92 (t\* = 960) |

**Primary comparisons** (ΔH = H(T-real) − H(control); the outcome label is computed by code from the
pre-registered rule):

| Control | Dataset | ΔH | Seeds better / worse | Wilcoxon p (one-sided / two-sided) | ΔH 95% CI (classes) | Outcome |
|---|---|---|---|---|---|---|
| C1 | CUB | +3.84 | 5/0 | 0.031 / 0.062 | [+1.60, +6.06] | supported |
| C1 | AWA2 | +2.39 | 5/0 | 0.031 / 0.062 | [+0.65, +5.14] | supported |
| C2 | CUB | +3.30 | 5/0 | 0.031 / 0.062 | [+0.73, +5.87] | supported |
| C2 | AWA2 | +2.51 | 5/0 | 0.031 / 0.062 | [+0.86, +4.81] | supported |
| C3 | CUB | +0.54 | 4/1 | 0.094 / 0.188 | [-0.35, +1.51] | partial |
| C3 | AWA2 | -1.51 | 1/4 | 0.969 / 0.125 | [-4.68, +1.67] | not supported |

C3 is two-sided; C1 and C2 are one-sided (ΔH > 0).

**Pre-registered sentences (use these, not new wording):**
- C1, both datasets: "An unrelated seen feature at the same handover does worse: the relative matters."
- C2, both datasets: "Pure noise started at the same step does worse: the relative's faint signal matters."
- C3, CUB (partial): "Per-node split times add value over one tuned handover. Consistent in direction, not
  significant at class level."
- C3, AWA2 (not supported): "A single validation-tuned handover does as well; split times guide the handover range
  but per-class timing is not shown to matter."

**Secondary results (descriptive only, no decision):**
- Schedule effect H(T-noise-th) − H(T-noise): CUB -1.59 (0/5 seeds better, CI [-2.57, -0.57]); AWA2 +0.68
  (5/5 seeds, CI [-0.01, +1.56]).
- T-rand-out diagnostics (Phase 4 H4 definitions, N = 200, mean over seeds):

  | Dataset | Start | Source-class capture | Ancestor capture | Diversity ratio |
  |---|---|---|---|---|
  | CUB | T-real | 0.391 | 0.593 | 0.719 |
  | CUB | T-rand-out | 0.109 | 0.257 | 0.784 |
  | AWA2 | T-real | 0.166 | 0.437 | 0.789 |
  | AWA2 | T-rand-out | 0.040 | 0.390 | 0.798 |

**Caveats stated in advance (prereg):**
- AWA2 C3 is a weak test of per-class timing. T-real's AWA2 test handovers are only 986, 990 and 993, so per-node
  and single-handover sampling differ little. A "not supported" C3 on AWA2 says little about per-class timing.
- On CUB, 4 classes have per-node handovers (773, 840) below the grid's bottom (900), so for those classes C3 also
  tests an earlier handover than any grid point.
- On AWA2 the root class (bat) has no outside seen classes and uses the T-real pool in T-rand-out (1 fallback per
  draw, 0 on CUB), so C1 effectively compares 9 of AWA2's 10 unseen classes.

## 5. Limitations and negatives (must appear in the paper)

1. **Weak base generator.** Our T-noise H (~40) is far below recent published GZSL methods (Section 8).
   The contribution is a controlled study of one change, not a SOTA result. On ZeroDiff (strong, one-step)
   the warm start did not help in a pre-registered pilot (Section 4b), so the gain is shown only for our
   multi-step generator. On fine-tuned features (Section 4c) our base model reaches H 53.95 on CUB, and the
   gain there is +3.01 on 5/5 seeds, but its class-level CI includes 0. On AWA2 the frozen settings broke the
   base model (H 25.79), so the AWA2 gain on those features says nothing about strong base models.
2. **Modest statistics.** 5 seeds → two-sided p cannot go below 0.062. CUB class-level CI includes 0.
3. **H3 fails as stated; H2 only partly holds** (late, narrow optimum; late simultaneous splits).
4. **Mechanism shown at group level only** (per-class ρ not significant).
5. **Toy caveat:** most of the toy warm-start gain disappeared once T-noise was fully trained. Our real
   models were trained to a validation-chosen epoch, but we have not shown that a larger T-noise model
   would not close the gap.
6. **Two datasets** (no SUN tree yet). AWA2 has only 10 unseen classes.
7. **E-cls vs E-com** compared on validation only, not on test.
8. AWA2 validation evaluation at N ≤ 1000 was noisy (same setting gave 43.9 and 38.4), hence N = 3000 and
   3 draws per seed at test.
9. Data version: Phase 1–2 numbers used the older xlsa17 split files and are not comparable with Phase 3+.

## 6. Figures (`figures/`) — suggested captions

| File | Paper slot | What it shows |
|---|---|---|
| `Fig1_schematic.{png,pdf}` | Fig 1 | Schematic (illustration, no data): (a) class tree with unseen u, its seen siblings c₁ and c₂, and their deepest ancestor a; (b) class branches along diffusion time, with the children of a sharing a trunk until the split time t_a (E-cls probe). T-real forward-noises a real seen feature of c₁ to the handover t_h (λ_h = λ_a − 2 log s), then runs reverse diffusion with u's attributes; T-noise runs the full path from x_T ~ N(0, I). (c) The softmax classifier is trained on real seen features and N synthetic features per unseen class. Code: `scripts/make_fig1.py`. |
| `Fig2_toy_W2_vs_handover.png` | Fig 2 | Toy: W2 to the true unseen Gaussian vs handover log-SNR for three trunks, oracle and learned, split estimators marked; sibling capture panel. 10 seeds. |
| `Fig2b_toy_training_budget.png` | App. | Toy: warm-start gain shrinks as the denoiser is trained longer. 3 seeds. |
| `Fig2c_toy_nongaussian.png` | App. | Toy: anisotropic and Student-t variants. 5 seeds. |
| `Fig3_H2_handover_{CUB,AWA2}_val.png` | Fig 3 | Validation H vs absolute handover t for T-real/T-gauss, T-noise reference, E-cls split-time band. Seed 0. |
| `Fig3b_split_time_curves_{CUB,AWA2}_val.png` | App. | E-cls probe accuracy vs noise for each tree node. |
| `Fig4_H3_gain_vs_depth.png` | Fig 4 | Per-class test gain over T-noise grouped by nearest seen ancestor level. |
| `Fig5_H4_leakage_diversity_{CUB,AWA2}.png` | Fig 5 | Test: sibling capture, ancestor capture and diversity vs handover log-SNR; 5 seeds, shaded = std. |
| `Fig6_leakage_vs_gain_per_class.png` | Fig 5b / App. | Per-class sibling capture at the frozen handover vs gain, coloured by ancestor level. |
| `App_train_loss_{CUB,AWA2}_val.png` | App. | Denoiser training loss curves (validation models). |
| `App_H4_ft_features_{CUB,AWA2}.png` | App. | H4 curves on the fine-tuned features (Phase 6). |

## 7. Tables (`tables/`)

- `phase3_h1_{cub,awa2}.md` — Table 1 (H1) with U/S/H/ZSL and statistics.
- `phase4_table2_{cub,awa2}.md` — Table 2 test rows: trunk type, T-real-sim, α-mix.
- `phase4_val_ablation.md` — Table 2 validation part: guidance w and N.
- `phase4_h3.md` — H3 by depth (T-real and T-gauss). `phase4_h3h4.md` — capture by depth vs gain.
- `phase4_compute.md` — NFE and wall-clock (appendix).
- `phase5_zerodiff_pilot.md` — Phase 5 pilot (appendix): ZeroDiff with and without the warm start.
- `phase4_table2_{cub,awa2}_ft.md` — Phase 6: all methods on fine-tuned features (Section 4c).
- `phase7_controls_{cub,awa2}.md` — Phase 7: the three controls, primary comparisons and outcomes (Section 4d).
- Missing for Table 2: split-time estimator (E-cls vs E-com) on test.

## 8. Related work and positioning (VERIFY EVERY ITEM before citing)

From `context/PLAN.md` Section 10 (identifiers given there, not yet checked by us): ZeroDiff (Ye et al.,
ICLR 2025, arXiv 2406.02929); ZeroDiff++ (arXiv 2602.12401); f-CLSWGAN (Xian et al., CVPR 2018); xlsa17
benchmark (Xian et al., TPAMI 2019); HGAN (Zhang, Li & Niu 2022, LNNS 283); CUB tree (Chen et al., ACM MM
2018); MKFNet (arXiv 2102.11566); taxonomy regularization (Xie et al. 2021); branched diffusion (Tseng et
al., arXiv 2212.10777); Biroli et al. 2024; Achilli et al. 2026; Sclocchi et al. 2025; Khilar 2026
(committor); Handke et al. 2026 (entropy); Li & Chen, critical windows (arXiv 2403.01633); SDEdit;
Warm-Start Diffusion (arXiv 2507.09212).

**Positioning points:**
- **HGAN** is the closest prior (coarse-to-fine along a class tree with a tuned mixing weight). It is a
  WGAN, transductive, and mixes *generated* parent features. Discuss in the introduction. Our α-mix
  ablation is the direct test. HGAN's own numbers are transductive and go only in a separate block.
- **ZeroDiff++ DiffGen** also starts reverse diffusion from noised real features, but from unlabeled
  **unseen test** features with pseudo-labels (test-time adaptation): transductive. Ours uses **seen
  relatives**, inductive, handover tied to a measured split time. State this early and clearly.
- **Published GZSL numbers (from a web search on 2026-12-14, NOT verified against the papers):**
  ZeroDiff H ≈ 81.6 CUB / 81.4 AWA2 / 59.8 SUN; ZeroDiff++ reports higher (≈ 85 CUB, ≈ 92 AWA2) using
  test-time adaptation on unseen test data, fine-tuned extractors and 1024-d text-derived CUB attributes.
  Many recent methods use stronger or fine-tuned backbones. Do not put any of these in a table until each
  is checked against its paper, with its setting (inductive/transductive, features) recorded.

## 9. Still to come

- ZeroDiff: closed by the pilot (Section 4b). Not planned unless the authors' trained models become
  available (their README mentions released models but gives no link).
- SUN (only if a verified scene hierarchy is found).
- Optional: 10 seeds for H1 (two-sided p < 0.05 becomes possible); E-cls vs E-com on test.

## 10. File index

- `figures/` — 16 PNGs + the Fig 1 PDF (Section 6).
- `tables/` — 13 markdown tables (Section 7).
- `data/main_results_test.csv` — all test rows with statistics.
- `data/per_seed_H_test.csv` — H per seed and method.
- `data/per_class_gain_depth_leakage_test.csv` — per unseen class: name, ancestor level, gains, captures.
- `data/h4_leakage_diversity_test.csv` — H4 curves vs handover (mean/std over 5 seeds).
- `data/validation_sweep_all_settings.csv` — every validation setting (trunk, w, N, s, absolute t).
- `data/split_times_by_node.csv` — E-cls (and validation E-com) split time for every tree node.
- `data/alpha_mix_validation_curve.csv` — α-mix tuning curves.
- `data/zerodiff_pilot_test.csv` — Phase 5 pilot, every draw and method (final and best classifier epoch).
- `data/strong_features_test.csv` — Phase 6: res101 vs ce_ce rows, all methods, with statistics.
- `data/per_seed_H_test_ft.csv` — Phase 6 H per seed and method.
- `data/controls_test.csv` — Phase 7: one row per method and dataset, statistics vs T-noise and the primary
  comparison (C1–C3) with its outcome.
- `data/per_seed_H_controls.csv` — Phase 7 H per seed and method.
- `data/fixed_t_validation.csv` — Phase 7 C3 selection on validation: every handover t and draw, the per-node
  reference, and which t was selected.
- `data/results.csv` — the full experiment log (every run, git commit, config hash).
- `data/raw/` — the original JSON outputs (per seed, per class, per draw).
- `context/` — PLAN.md, phase gate reports, Phase 5, 6 and 7 pre-registrations and outcomes, ZeroDiff notes,
  data-version note, frozen configs, class trees + provenance.

Code: github.com/ArtExists/WSGan, branch `phase3`. Rebuild this pack: `python scripts/make_paper_pack.py`.
