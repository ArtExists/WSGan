# Phase 5 pilot: pre-registration (written 2026-12-14, before any pilot result)

Purpose: a cheap go/no-go check of whether the hierarchy-timed warm start changes ZeroDiff's GZSL H at all,
before spending ~24+ GPU-hours on full-length training. Full-length runs (300 + 300 epochs) cost about
8 GPU-h per seed on CUB and 16 on AWA2 (results/logs/log_phase5_*_timing.txt).

## Fixed settings
- ZeroDiff code: github.com/FouriYe/ZeroDiff_ICLR25 @ f34750d, patched by scripts/zerodiff/patch_zerodiff.py
  (crash fixes, final checkpoints, ZeroDiff's own test evaluation switched off). Hyper-parameters are the
  official script values (scripts/zerodiff/zd_args.py), except the epoch count.
- Schedule: DRG 30 epochs, then DFG 30 epochs. Checkpoints from the final epoch (no selection on test).
- Training seed 0; 3 generation draws (generator seed 1000*seed + 100 + r, classifier seed 10*seed + r, shared
  by all methods within a draw).
- Generation: 1 step, as in ZeroDiff's default sampler. Methods (scripts/zerodiff/trunk_eval.py):
  - T-noise: x_4 ~ N(0, I) (ZeroDiff's default)
  - T-real_kpred: x_k = sqrt(abar_k) x_rel + sqrt(1 - abar_k) eps at the level k predicted by E-cls
    (model-free probe on trainval features, delta = 0.05), x_rel a seen feature from the deepest seen ancestor
  - T-real_k4, T-real_k3: same at a fixed level (secondary)
- Classifier: ZeroDiff's own GZSL softmax classifier on visual features (variant V), 25 epochs, syn_num from the
  official script. Primary metric: H at the classifier's final epoch. The best-epoch H is recorded but secondary.

## Primary comparison and decision rule
Primary: Delta H = H(T-real_kpred) - H(T-noise), final-epoch classifier, mean over the 3 draws, per dataset.

- Go (train full-length models): Delta H >= +1.0 on at least one dataset, with Delta H > 0 on all 3 draws of that
  dataset.
- Otherwise stop: no further ZeroDiff training. The pilot is reported as is (appendix), whichever way it
  comes out.

## Caveats stated in advance
- One training seed and a short schedule: this is a feasibility check, not a main-table result.
- The comparison uses test classes. That is why the rule above is fixed now and the outcome is reported
  either way. Nothing else (k, delta, schedule, classifier) is changed after seeing it.
