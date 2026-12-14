# Phase 5 pilot: outcome (ZeroDiff + hierarchy-timed warm start)

Pre-registration: results/phase5_pilot_prereg.md (committed in 4092d0e before the runs).
Data: results/zerodiff_{cub,awa2}_pilot_seed0.json; logs in results/logs/log_phase5_*_pilot.txt,
results/logs/zerodiff_pilot_*/, memory traces in results/logs/mem_phase5_*_pilot.txt. results.csv rows:
phase5_pilot_*.

Setting: official ZeroDiff hyper-parameters, DRG 30 + DFG 30 epochs, final-epoch checkpoints, training seed 0,
3 paired generation draws, ZeroDiff's own GZSL classifier (V), H at the classifier's final epoch.

## Result (H, %, test)

| Dataset | T-noise (ZeroDiff default) | T-real_kpred | ΔH per draw | mean ΔH |
|---|---|---|---|---|
| CUB | 78.88 | 78.84 | −0.08, −0.09, +0.05 | −0.04 |
| AWA2 | 65.87 | 66.12 | +0.14, +0.19, +0.41 | +0.25 |

Secondary (fixed level): CUB k4 ΔH 0.00, k3 −0.02; AWA2 k4 −0.02, k3 +0.16 (means over the 3 draws).

Predicted handover levels (E-cls on trainval features): CUB k=2 for 29 unseen classes, k=3 for 14, k=4 for 7;
AWA2 k=3 for 6, k=2 for 4. At k=2 the warm start keeps sqrt(abar)=0.28 of the seen relative, so the
input was clearly different from noise, yet the output barely changed.

## Decision (pre-registered rule)
Go required mean ΔH >= +1.0 on at least one dataset with ΔH > 0 on all 3 draws. CUB: −0.04. AWA2: +0.25
(positive on all 3 draws, but below +1.0). **Decision: stop.** No full-length ZeroDiff training.

## Reading
- ZeroDiff is a one-step generator (n_T = 4, sampling from the last level) with strong conditioning
  (class semantics plus a contrastive representation r0). The near-zero change at k=2 suggests its output
  depends little on the noisy input x_t. This is a hypothesis; it was not tested directly.
- The warm start's benefit in Phases 3-4 came from a 1000-step, 50-step-DDIM sampler whose trajectory starts
  from x_T. The pilot indicates that the benefit does not transfer to a one-step, heavily conditioned
  generator. This is a scope limit for the paper (appendix, negative result).
- Side observations (not part of the decision): after 30 + 30 epochs ZeroDiff reaches final-epoch H 78.9 on
  CUB. On AWA2 the final-epoch H (65.9) is far below the best classifier epoch (about 76), so ZeroDiff's
  AWA2 numbers depend strongly on choosing the classifier epoch on test.
- One training seed and a short schedule: a feasibility check, not a main-table result.
