# Phase 4: sibling capture by ancestor depth, and its link to the per-class gain

Capture at the frozen T-real handover (test split, mean over 5 seeds, N=200 per class). Gain = per-class GZSL accuracy, T-real minus T-noise (pp), from the H3 analysis.

## CUB

| depth | n | sibling capture T-real | sibling capture T-real-sim | ancestor capture | mean gain (pp) |
|---|---|---|---|---|---|
| order | 4 | 0.150 | 0.360 | 0.786 | +0.23 |
| family | 17 | 0.325 | 0.438 | 0.573 | +7.11 |
| genus | 29 | 0.463 | 0.577 | 0.579 | -0.41 |

Spearman (sibling capture vs gain), all 50 classes: rho=-0.15, p=0.292

## AWA2

| depth | n | sibling capture T-real | sibling capture T-real-sim | ancestor capture | mean gain (pp) |
|---|---|---|---|---|---|
| root | 1 | 0.045 | 0.019 | 1.000 | +0.31 |
| order | 3 | 0.056 | 0.201 | 0.442 | +0.95 |
| family | 5 | 0.270 | 0.308 | 0.388 | +4.64 |
| genus | 1 | 0.101 | 0.101 | 0.101 | +2.03 |

Spearman (sibling capture vs gain), all 10 classes: rho=+0.32, p=0.365

