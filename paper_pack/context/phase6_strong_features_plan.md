# Phase 6 plan: our generator on ZeroDiff's fine-tuned features (pre-registration)

Status: approved by the user on 2026-12-14 and frozen in git before any Phase 6 run.

## Question
Our base generator is weak (test H about 40 to 44, ResNet-101 xlsa17 features). Does the hierarchy-timed warm start
still help when the same generator works on strong features? This answers the reviewer objection "it only
helps a weak model". The ZeroDiff pilot (results/phase5_pilot.md) asked a different question: a different,
one-step generator.

## What changes, and what does not
Exactly one change: visual features. Instead of xlsa17 `res101.mat` we use ZeroDiff's `ce_ce.mat`, a ResNet-101
fine-tuned with cross-entropy on trainval images only (data/zerodiff/<DS>/ce_ce.mat; Kaggle datasets
wsgan-zerodiff-cub / wsgan-zerodiff-awa2, already uploaded). Checks already done: same shape (N x 2048),
rows aligned with res101 (a probe on res101 labels gives CUB 0.906, AWA2 0.991), non-negative like res101.

Unchanged and frozen (from configs/*_test.yaml and *_test_phase3.yaml, chosen on validation with res101):
- xlsa17 v2.0 splits, labels from res101.mat, our class attributes (CUB 312-d, AWA2 85-d), class trees.
- Preprocessing: L2 normalise, then standardise with seen-train statistics.
- Denoiser, T = 1000, DDIM 50, training epochs (CUB 800, AWA2 1200), final-epoch checkpoint.
- Guidance w, N per class, handover scale s, delta = 0.05 (CUB: w 1.0, N 300, s 0.75 for T-real;
  AWA2: w 0.0, N 3000, s 2.0).
- alpha-mix alpha (CUB 0.1, AWA2 0.5, from results/phase4_alpha_*_val.json). T-real-sim uses the T-real s.
- Classifier (linear softmax, 60 epochs), 5 seeds x 3 draws, Wilcoxon and class bootstrap as in Phases 3-4.

Recomputed, model-free and without test classes: E-cls split times per tree node on the new seen trainval
features. The handover rule is frozen, but its input changes (fine-tuned features separate earlier).

## Why no re-tuning
The fine-tuning saw every trainval image, and our validation unseen classes are trainval classes. Validation
on these features is therefore leaked and cannot be used for tuning. All settings stay frozen from the res101
validation runs. The cost: the frozen settings may suit these features less well, for every method alike,
since all methods share one trained model per seed.

## Pre-registered comparisons (test)
- Primary: ΔH = H(T-real) - H(T-noise) per dataset, mean over 5 seeds x 3 draws; paired Wilcoxon over seeds,
  class bootstrap CI (2000).
- Secondary: T-gauss, T-real-sim, alpha-mix vs T-noise; U, S, ZSL accuracy; base T-noise H.
- Reading, fixed now: if the primary ΔH > 0 with the bootstrap CI excluding 0 on at least one dataset, we say
  "the gain survives strong features" for that dataset. Otherwise it is reported as a limitation. Results are
  reported either way.

## Caveats stated in advance
- ce_ce features are fine-tuned on trainval images: inductive for test (no test image or unseen class used),
  the same assumption as ZeroDiff's own results. Say so in the paper.
- The class attributes differ from ZeroDiff's (CUB: 312-d attributes, not 1024-d sentence embeddings), so our
  H is not directly comparable to ZeroDiff's numbers.

## Implementation (after approval)
1. src/data.py: optional `feature_file` (default res101). Read `features` (N x 2048, no transpose); assert the
   row count equals the res101 label count.
2. New configs cub_test_ft.yaml, awa2_test_ft.yaml (+ *_test_phase3_ft.yaml): copies of the frozen ones with
   only `feature_file`, experiment_id and checkpoint names changed, so no Phase 3-4 file is overwritten.
3. Wire `feature_file` through train.py, test_phase3.py and phase4_gpu.py. Read alpha from the existing
   Phase 4 file; no new alpha tuning.
4. CPU smoke test locally (tiny epochs, 1 seed) for the whole chain.
5. Kaggle, one runner per dataset (CUB on shreyaschangder, AWA2 on evildeity), inputs wsgan-code +
   wsgan-zerodiff-<ds>: train 5 seeds -> split times -> Table 1 methods -> T-real-sim and alpha-mix -> summary.
6. results.csv rows, results/phase6_*.json and tables, then a paper-pack section.

## Cost (estimate)
The same as the Phase 3 + 4 test runs: one Kaggle T4 session per dataset. Training is small (about 11k
optimiser steps per seed on CUB, 55k on AWA2); generation and classification take about 20-25 s per draw
(results/phase4_compute.md). The wall-clock time of the earlier sessions was not logged, so the first run
measures it.
