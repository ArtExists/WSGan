# Phase 5 pilot: warm start on ZeroDiff (test, H %, seed 0, 30 + 30 epochs, mean of 3 paired draws)

| Dataset | Method | H (final epoch) | ΔH vs T-noise | ΔH per draw | H (best classifier epoch) |
|---|---|---|---|---|---|
| CUB | T-noise | 78.88 | +0.00 | +0.00, +0.00, +0.00 | 79.17 |
| CUB | T-real_kpred | 78.84 | -0.04 | -0.08, -0.09, +0.05 | 79.24 |
| CUB | T-real_k4 | 78.88 | -0.00 | +0.00, +0.02, -0.02 | 79.18 |
| CUB | T-real_k3 | 78.87 | -0.02 | -0.04, +0.08, -0.08 | 79.27 |
| AWA2 | T-noise | 65.87 | +0.00 | +0.00, +0.00, +0.00 | 76.26 |
| AWA2 | T-real_kpred | 66.12 | +0.25 | +0.14, +0.19, +0.41 | 76.24 |
| AWA2 | T-real_k4 | 65.85 | -0.02 | -0.05, -0.01, -0.01 | 76.24 |
| AWA2 | T-real_k3 | 66.03 | +0.16 | +0.02, +0.32, +0.13 | 76.30 |

Pre-registered rule (context/phase5_pilot_prereg.md): continue only if mean ΔH(T-real_kpred) >= +1.0
on a dataset with ΔH > 0 on all 3 draws. Not met on either dataset, so ZeroDiff training stopped.
