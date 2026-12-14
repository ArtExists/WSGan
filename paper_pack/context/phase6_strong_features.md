# Phase 6 outcome: our generator on ZeroDiff's fine-tuned features (test)

Pre-registration: results/phase6_strong_features_plan.md (frozen in 17d57c6 before any run). Code at b2670ed.
Runs: Kaggle T4, CUB on wsgan-phase6-cub, AWA2 on wsgan-phase6-awa2. 5 seeds x 3 sampling draws, all settings
frozen from the res101 validation runs; only the visual features changed (ZeroDiff `ce_ce.mat`).
Source tables: results/phase4_table2_{cub,awa2}_ft.md (Table 1 methods also in phase3_h1_*_ft.md).
Rows: results.csv experiment_ids `phase6_<ds>_ft_test_*` and `phase4_<ds>_ft_test_*`.

## Primary comparison: ΔH = H(T-real) - H(T-noise)

| dataset | features | T-noise H | T-real H | ΔH | seeds better | Wilcoxon p (greater / two-sided) | ΔH 95% CI (classes) |
|---|---|---|---|---|---|---|---|
| CUB | res101 (Phase 4) | 40.39 | 42.09 | +1.71 | 5/5 | 0.031 / 0.062 | [-0.50, +3.98] |
| CUB | ce_ce (Phase 6) | 53.95 | 56.96 | +3.01 | 5/5 | 0.031 / 0.062 | [-0.34, +6.51] |
| AWA2 | res101 (Phase 4) | 40.22 | 43.41 | +3.19 | 5/5 | 0.031 / 0.062 | [+1.25, +5.66] |
| AWA2 | ce_ce (Phase 6) | 25.79 | 34.49 | +8.70 | 5/5 | 0.031 / 0.062 | [+5.33, +12.35] |

## Reading, as fixed in advance

- **CUB: rule not met.** ΔH is positive on every seed and larger than with res101 (+3.01 vs +1.71). The base
  generator is much stronger here (H 53.95 vs 40.39). The class-bootstrap CI still includes 0, so under the
  pre-registered rule this is reported as a limitation, not as "the gain survives strong features". The res101 CUB
  primary CI also included 0.
- **AWA2: rule met, with a caveat that must be stated alongside it.** The CI excludes 0, but the base model
  collapsed on these features under the frozen settings. T-noise H fell from 40.22 to 25.79: U fell from 26.40 to
  15.06 while S rose from 84.54 to 90.60. The +8.70 is therefore mostly the warm start repairing a badly configured
  baseline. It is not evidence about a *strong* base model. The plan foresaw that frozen settings might suit these
  features poorly. Re-tuning is not possible, because validation is leaked by the trainval fine-tuning.

## Secondary comparisons (vs T-noise, same table)

| dataset | method | ΔH | seeds better | CI |
|---|---|---|---|---|
| CUB | T-gauss | +3.87 | 5/5 | [+1.04, +7.01] |
| CUB | T-real-sim | +3.07 | 5/5 | [-0.27, +6.45] |
| CUB | alpha-mix (α 0.1) | -0.51 | 1/5 | [-1.36, +0.39] |
| AWA2 | T-gauss | +10.23 | 5/5 | [+6.52, +13.81] |
| AWA2 | T-real-sim | +9.62 | 5/5 | [+7.08, +12.41] |
| AWA2 | alpha-mix (α 0.5) | +0.62 | 1/5 | [-3.84, +5.41] |

Notes:
- On CUB, T-gauss has a CI that excludes 0, but it is secondary. With res101 it was -0.45 on CUB, so the ordering of
  the trunk variants is not stable across features.
- alpha-mix (the train-time ablation) gives no gain on either dataset with these features. The warm start at sampling
  time does.
- E-cls split times were recomputed on the new features (model-free, seen classes only). CUB uses 28 split nodes and
  the median split time t is 972 (log_snr -6.26).

## Caveats (as pre-registered)
- The ce_ce features are fine-tuned on trainval images only. Test is still inductive (no test image and no unseen
  class is used), which is the same assumption as ZeroDiff's own results.
- Our class attributes differ from ZeroDiff's (CUB 312-d attributes, not 1024-d sentence embeddings), so these H
  values are not comparable with ZeroDiff's published numbers.
