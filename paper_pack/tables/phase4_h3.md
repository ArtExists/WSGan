# Phase 4, H3: gain over T-noise by depth of the nearest seen ancestor (test split)

Per-class GZSL unseen accuracy, averaged over 5 seeds x 3 sampling draws; gain = method - T-noise (percentage points). CI: bootstrap over classes in the depth group.

## CUB

Unseen classes per depth: order 4, family 17, genus 29

| method | depth | n classes | mean gain | 95% CI | classes gaining |
|---|---|---|---|---|---|
| T-real | order | 4 | +0.23 | [-1.69, +1.97] | 2/4 |
| T-real | family | 17 | +7.11 | [+2.04, +12.74] | 13/17 |
| T-real | genus | 29 | -0.41 | [-3.09, +2.11] | 17/29 |
| T-real | all (Spearman depth vs gain) | 50 | +2.20 | rho=-0.18, p=0.216 | 32/50 |
| T-gauss | order | 4 | +1.76 | [+0.28, +3.42] | 3/4 |
| T-gauss | family | 17 | +2.25 | [-1.37, +6.12] | 9/17 |
| T-gauss | genus | 29 | -2.28 | [-4.73, +0.00] | 11/29 |
| T-gauss | all (Spearman depth vs gain) | 50 | -0.42 | rho=-0.28, p=0.053 | 23/50 |

## AWA2

Unseen classes per depth: root 1, order 3, family 5, genus 1

| method | depth | n classes | mean gain | 95% CI | classes gaining |
|---|---|---|---|---|---|
| T-real | root | 1 | +0.31 | [+nan, +nan] | 1/1 |
| T-real | order | 3 | +0.95 | [-0.59, +3.35] | 2/3 |
| T-real | family | 5 | +4.64 | [+2.22, +7.40] | 5/5 |
| T-real | genus | 1 | +2.03 | [+nan, +nan] | 1/1 |
| T-real | all (Spearman depth vs gain) | 10 | +2.84 | rho=+0.56, p=0.094 | 9/10 |
| T-gauss | root | 1 | +0.24 | [+nan, +nan] | 1/1 |
| T-gauss | order | 3 | -0.96 | [-4.78, +1.19] | 2/3 |
| T-gauss | family | 5 | +3.48 | [+0.62, +6.60] | 4/5 |
| T-gauss | genus | 1 | -0.99 | [+nan, +nan] | 0/1 |
| T-gauss | all (Spearman depth vs gain) | 10 | +1.38 | rho=+0.03, p=0.928 | 7/10 |

