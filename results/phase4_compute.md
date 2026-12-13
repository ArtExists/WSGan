# Phase 4: compute (test runs, Kaggle T4)

NFE = denoiser evaluations per synthetic sample (classifier-free guidance counts 2 per step). Time = seconds per (seed, draw): generate all unseen features, train and evaluate the classifier.

| dataset | method | NFE | relative NFE | time (s), mean | first draw incl. Gaussian fit (s) |
|---|---|---|---|---|---|
| CUB | T-noise_w1.0_N300_s1.0 | 98 | 1.00 | 21 | — |
| CUB | T-real_w1.0_N300_s0.75 | 91 | 0.93 | 19 | — |
| CUB | T-gauss_w1.0_N300_s1.0 | 93 | 0.95 | 21 | 181 |
| AWA2 | T-noise_w0.0_N3000_s1.0 | 49 | 1.00 | 25 | — |
| AWA2 | T-real_w0.0_N3000_s2.0 | 50 | 1.02 | 25 | — |
| AWA2 | T-gauss_w0.0_N3000_s2.0 | 50 | 1.02 | 26 | 127 |
