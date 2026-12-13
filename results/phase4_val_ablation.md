# Phase 4, Table 2 (validation): guidance scale and N

Best validation H (%) for each value, maximised over the other settings (s for warm starts). One seed, from the Phase 3 sweeps (CUB: run v5, AWA2: run v6). Validation only, never used on test.

## CUB: w

| trunk | w=0.0 | w=1.0 | w=2.0 | w=4.0 |
|---|---|---|---|---|
| T-noise | 33.65 | 41.84 | 36.66 | 26.29 |
| T-real | 40.31 | 44.57 | 41.46 | 32.18 |
| T-gauss | 40.12 | 43.35 | 40.27 | 29.69 |

## CUB: N

| trunk | N=100 | N=300 | N=1000 |
|---|---|---|---|
| T-noise | 38.86 | 41.84 | 40.60 |
| T-real | 41.67 | 44.57 | 42.55 |
| T-gauss | 38.34 | 43.35 | 41.76 |

## AWA2: w

| trunk | w=0.0 | w=1.0 | w=2.0 | w=4.0 |
|---|---|---|---|---|
| T-noise | 47.06 | 38.77 | 29.66 | 17.35 |
| T-real | 49.07 | 40.62 | 33.35 | 21.97 |
| T-gauss | 47.44 | 42.33 | 29.65 | 17.87 |

## AWA2: N

| trunk | N=300 | N=1000 | N=3000 |
|---|---|---|---|
| T-noise | 34.87 | 38.42 | 47.06 |
| T-real | 38.44 | 45.79 | 49.07 |
| T-gauss | 40.02 | 47.44 | 46.29 |

