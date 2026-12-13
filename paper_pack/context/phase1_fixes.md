# Phase 1 Gate Fixes Report

All experiments below were logged to [results/results.csv](file:///C:/Users/ALOK/ZeroDiff/results/results.csv) with git commit (`59bf3cf` for library code), config hashes, and fixed seeds. Unit tests (10/10 passing via `python -m unittest discover -s tests -v`) include new tests in [tests/test_diagnostics.py](file:///C:/Users/ALOK/ZeroDiff/tests/test_diagnostics.py).

---

## Task A: Debug `E-com`

### Settings Inspected
- **Script:** [scripts/run_phase1_task_a.py](file:///C:/Users/ALOK/ZeroDiff/scripts/run_phase1_task_a.py)
- **Restarts (`k`):** `12` (default); **decided threshold:** `11/12` (`91.7%`).
- **Output classifier:** `LinearSoftmaxClassifier` trained on seen classes only, evaluated by taking argmax over `fam0` seen children `[1, 2]`.
- **Clean test accuracy:** `98.83%` on all 8 seen classes; `98.83%` on `fam0` seen children `[1, 2]` (above the 95% gate).
- **Attributes during reverse `E-com`:** `cond=None` (null / unconditional).
- **Reference splits (seed 0, `n_grid=25/30`):** analytic = `879` ($\text{log-SNR} = -3.31$), `E-cls` ($\delta=0.05$) = `755` ($\text{log-SNR} = -1.82$).

### `E-com` Sweep (`k` and Decided Threshold)

| Score Source | `k` | `9/12` (75%) | `10/12` (83.3%) | `11/12` (91.7%) | `12/12` (100%) |
|---|---|---|---|---|---|
| **Oracle** | 12 | `970` (-6.12) | `608` (-0.71) | `465` (+0.19) | `329` (+1.09) |
| **Oracle** | 32 | `608` (-0.71) | `465` (+0.19) | `329` (+1.09) | `219` (+1.99) |
| **Oracle** | 64 | `608` (-0.71) | `465` (+0.19) | `329` (+1.09) | `219` (+1.99) |
| **Learned MLP** | 12 | `986` (-7.65) | `730` (-1.61) | `465` (+0.19) | `329` (+1.09) |
| **Learned MLP** | 32 | `608` (-0.71) | `465` (+0.19) | `329` (+1.09) | `219` (+1.99) |

*(Values are `t_a (log-SNR)`.)*

### Diagnosis
- **What was found:**
  1. There is **no classifier failure** (98.83% clean accuracy) and **no denoiser discrepancy**: Oracle and Learned MLP `E-com` produce identical `t_a` across `k=32` and nearly identical values at `k=12`.
  2. **`E-com` at `11/12` measures early split onset, not full sibling collapse.** Under deterministic unconditional DDIM (`eta=0`), a restart flips sibling iff the forward noise `q_sample` pushes `x_t` across the mid-plane between siblings (`p_commit(t) = Phi(sqrt(ab)*(delta2/2)/sqrt(v_t))`). Requiring `>= 11/12` (`91.7%`) consistency causes the median point to drop below threshold when single-restart accuracy is still ~89% (`log-SNR ~ +0.2 to +1.1`, `t = 329-465`). By contrast, `E-cls` (`chance + 0.05 = 55%`) measures near-complete indistinguishability at `log-SNR ~ -1.8 to -3.3`.
  3. At `k=12, 9/12`, `t_a` jumped spuriously to `970/986` because `P(Bin(12, 0.5) >= 9) = 0.073` triggers occasional false "decided" hits in the high-noise tail under the "stays undecided for all `>= j`" rule; increasing `k` to `32` or `64` removes this artifact (`t_a = 608`).
- **What is still unexplained:** Whether using stochastic reverse sampling (`eta > 0`) from a *fixed* `x_t` (rather than deterministic ODE across independent forward draws) or a lower committor threshold (e.g., `9/12` with `k >= 32`) aligns `E-com` closer to the empirical optimum on real ResNet features. We did **not** tune `E-com` to match `879`.

---

## Task B: Denoiser Training Budget Check

**Script:** [scripts/run_phase1_task_b.py](file:///C:/Users/ALOK/ZeroDiff/scripts/run_phase1_task_b.py) | **Figure:** [phase1_task_b_budget.png](file:///C:/Users/ALOK/ZeroDiff/results/figures/phase1_task_b_budget.png) (3 seeds `[0, 1, 2]`).

| Budget | Grad Steps | Seen Val Loss | `T-noise` $W_2$ | Best `T-real` $W_2$ | Best `T-gauss` $W_2$ | Gain `T-noise - best T-real` |
|---|---|---|---|---|---|---|
| `current` (400ep, w=256) | 5,200 | `0.1980 ± 0.0029` | `1.2760 ± 0.0959` | `0.6086 ± 0.0127` | `0.6126 ± 0.0154` | **`0.6675`** |
| `4x_steps` (1600ep, w=256) | 20,800 | `0.1992 ± 0.0031` | `0.7477 ± 0.0458` | `0.6997 ± 0.0544` | `0.6984 ± 0.0530` | **`0.0480`** |
| `4x_steps_2x_width` (1600ep, w=512) | 20,800 | `0.2173 ± 0.0039` | `0.7593 ± 0.0414` | `0.7553 ± 0.0387` | `0.7604 ± 0.0391` | **`0.0041`** |

- **What was found:**
  1. **~93% of the 400-epoch warm-start gain (`0.6675`) came from `T-noise` being undertrained at high noise (`t > 800`)**, even though the overall seen validation loss (`0.1980`) looked converged because uniform-$t$ sampling averages across all $t \in [1, 1000]$.
  2. With `4x_steps (w=256)`, `T-noise` $W_2$ drops from `1.2760` to `0.7477`, leaving a **modest positive gain of `0.0480`** (`~6.4%`, comparable to the oracle's `0.0258` gap).
  3. Doubling width to `w=512` at 1600 epochs **overfits** the 3,200 training points (`val_loss` worsens from `0.1980` to `0.2173`), raising warm-start $W_2$ (`0.7553`) and erasing the gain (`0.0041`).
- **What is still unexplained:** Whether on complex non-isotropic real features (CUB/AWA2) a fully converged denoiser retains a larger warm-start advantage than on this simple linear-attribute isotropic toy, and why `best T-real` crept up from `0.6086` (`400ep`) to `0.6997` (`1600ep`) even at `w=256` (likely mild memorization of seen training points at mid/low-$t$, since `val_loss` also ticked up slightly from `0.1980` to `0.1992`).

---

## Task C: Argmin with Uncertainty on a Log-SNR Axis (10 Seeds)

**Script:** [scripts/run_phase1_tasks_cde.py](file:///C:/Users/ALOK/ZeroDiff/scripts/run_phase1_tasks_cde.py) | **Figure:** [phase1_toy_gate_v2.png](file:///C:/Users/ALOK/ZeroDiff/results/figures/phase1_toy_gate_v2.png) (10 seeds `[0..9]`, converged `1600ep, w=256` budget, `E-com` at `k=32, 29/32`).

- **10-seed aggregate baselines:**
  - Exact Oracle: `T-noise = 0.5111 ± 0.0035`, `T-real min = 0.4853 ± 0.0024`
  - Converged MLP: `T-noise = 0.7787 ± 0.0979`, `T-real min = 0.7335 ± 0.0968`, `T-gauss min = 0.7358 ± 0.0946`
  - Estimators (mean ± std across 10 seeds): `Analytic = 878.4 ± 13.4` (`-3.31`), `E-cls = 797.0 ± 56.0` (`-2.30`), `E-com (k=32, Oracle & MLP) = 342.6 ± 43.0` (`+1.00`)

| Trunk | Curve Argmin `t` (log-SNR) | Argmin Boot 95% CI (log-SNR) | 1-SE Region (log-SNR) | 1-SE Width | Estimator Offset `est - argmin` (log-SNR, 95% CI) |
|---|---|---|---|---|---|
| **T-real** | `806` (`-2.33`) | `[-5.65, -2.33]` | `[-7.04, -0.33]` | `6.71` (`432` steps) | Analytic: `-0.98` `[-1.07, +2.34]`<br>`E-cls`: **`+0.03`** `[-0.28, +3.53]`<br>`E-com`: **`+3.33`** `[+3.15, +6.65]` |
| **T-gauss** | `859` (`-3.00`) | `[-5.65, -1.67]` | `[-7.04, -0.33]` | `6.71` (`432` steps) | Analytic: `-0.32` `[-1.65, +2.38]`<br>`E-cls`: **`+0.70`** `[-0.76, +3.57]`<br>`E-com`: **`+4.00`** `[+2.76, +6.65]` |

- **What was found:**
  1. Once trained to convergence (`1600ep`), the population-curve argmin (`t=806` for `T-real`, `t=859` for `T-gauss`) aligns closely with **`E-cls`** (offset `+0.03` and `+0.70` log-SNR, 95% CIs cover `0`) and **Analytic** (offset `-0.98` and `-0.32` log-SNR, 95% CIs cover `0`).
  2. **`E-com` (`k=32, 29/32`) is off by `+3.33` to `+4.00` log-SNR units** (95% CI strictly positive, `[+2.76, +6.65]`), placing handover on the high-error sibling-biased slope (`W2 ~ 0.84 > T-noise = 0.779`).
  3. Because the converged MLP gain over `T-noise` is small (`~0.03` in curve mean vs `SE ~ 0.03`), the **1-SE region is very wide** (`6.71` log-SNR units, `t in [537, 969]`).
- **What is still unexplained:** Individual seed variation in `T-noise` and argmin (e.g., seed 5 had higher `T-noise = 1.029` and earlier argmin `443`) creates a wide 1-SE plateau.

---

## Task D: Delta Sensitivity of Analytic Split and `E-cls`

Computed with `n_grid=50` evenly spaced in log-SNR (analytic: `n_mc=8000`; `E-cls`: seeds `[0, 1, 2]`; `E-com` shown for reference, independent of $\delta$).

| $\delta$ | Analytic `t_a` | Analytic log-SNR | `E-cls` `t_a` (mean ± std) | `E-cls` log-SNR | `E-com` (`k=32, 29/32`) `t_a` (log-SNR) |
|---|---|---|---|---|---|
| `0.02` | `956` | `-5.36` | `929.3 ± 92.2` | `-7.25` | `342.6` (`+1.00`) |
| `0.05` | `868` | `-3.13` | `815.7 ± 58.4` | `-2.55` | `342.6` (`+1.00`) |
| `0.10` | `754` | `-1.82` | `680.0 ± 28.3` | `-1.22` | `342.6` (`+1.00`) |
| `0.15` | `640` | `-0.93` | `596.0 ± 31.1` | `-0.64` | `342.6` (`+1.00`) |

- **What was found:** Both the analytic split and `E-cls` vary smoothly and monotonically with $\delta$, with `E-cls` tracking the analytic split within `~0.3–0.6` log-SNR units across $\delta \in [0.05, 0.15]$ (and `delta=0.05` falls squarely in the Task C optimal region). At `delta=0.02`, 5-fold CV noise across 800 points causes higher variance (`±92.2` steps) near the tail.
- **What is still unexplained:** None — finite-sample variance at $\delta=0.02$ is expected when accuracy approaches `0.52`.

---

## Task E: Unified Sibling Capture Diagnostic

- **Code & unit test fix:** Updated `sibling_capture_rate` and added `nearest_seen_sibling_by_mean` in [src/diagnostics.py](file:///C:/Users/ALOK/ZeroDiff/src/diagnostics.py). Capture is strictly evaluated on **generated `t=0` outputs** using a seen-only species classifier (logits restricted to `seen_classes`), against the source sibling `src_y` for `T-real` and against `nearest_seen_sibling_by_mean` for `T-gauss` and `T-noise`.
- **Unit test:** `test_capture_measured_on_generated_outputs_not_noised_trunk` in [tests/test_diagnostics.py](file:///C:/Users/ALOK/ZeroDiff/tests/test_diagnostics.py) passes (`cap_gen_s0 - cap_gen_u > 0.20` at identical `x_trunk`), confirming capture reflects `t=0` outputs.
- **Results (Panel 3 of [phase1_toy_gate_v2.png](file:///C:/Users/ALOK/ZeroDiff/results/figures/phase1_toy_gate_v2.png), 10 seeds):**
  - `T-noise` sanity check: **`0.513 ± 0.077`** (matches 50% chance between the 2 seen siblings).
  - `T-real`: drops smoothly from **`0.953`** at `log-SNR = +3.0` to **`0.556`** at `E-cls (-2.30)` and **`0.501`** at `log-SNR = -7.0`.
  - `T-gauss`: stays flat at **`~0.50–0.52`** across all handover times.
- **Why the old `T-real` capture curve looked like the Bayes identifiability curve:** Algebraically, under a linear Gaussian reverse ODE, `x_gen` contracts residual sibling bias by $\sigma_0 / \sqrt{v_t}$, so its linear-classifier SNR $\frac{\sqrt{\bar{\alpha}}(\Delta_2/2)}{\sqrt{v_t}}$ is identical to that of `x_trunk` at $t_h$. Even though it *was* computed at `t=0`, the two curves coincide for isotropic Gaussians.
- **What is still unexplained:** None.

---

## Task F: Non-Gaussian Toy Variants (`anisotropic` and `student_t`, 5 Seeds)

**Script:** [scripts/run_phase1_task_f.py](file:///C:/Users/ALOK/ZeroDiff/scripts/run_phase1_task_f.py) | **Figure:** [phase1_task_f_nongaussian.png](file:///C:/Users/ALOK/ZeroDiff/results/figures/phase1_task_f_nongaussian.png) (5 seeds `[0..4]`, learned MLP `1600ep, w=256` ONLY — exact closed-form score does not exist and is explicitly blocked in [src/toy_gmm.py](file:///C:/Users/ALOK/ZeroDiff/src/toy_gmm.py)).

| Variant (5 seeds) | Metric | `T-noise` | Best `T-real` | Best `T-gauss` | Low-$t$ Capture `T-real` vs `T-gauss` (`T-noise` chance) |
|---|---|---|---|---|---|
| `anisotropic` (5 high-var dims) | Exact Gaussian $W_2$ | `1.766 ± 0.035` | `1.728 ± 0.032` | `1.728 ± 0.030` | **`0.963 ± 0.014`** vs **`0.471 ± 0.030`** (`0.475 ± 0.066`) |
| `student_t` (`df=5`) | Empirical OT-$W_2$ | `2.551 ± 0.056` | `2.269 ± 0.031` | `2.263 ± 0.032` | **`0.952 ± 0.007`** vs **`0.507 ± 0.020`** (`0.575 ± 0.059`) |

- **What was found:**
  1. **A strong leakage gap appears on both variants** (first half of H4): at low noise (`log-SNR = +3.0`), `T-real` leaks source sibling identity at **95–96%**, while `T-gauss` suppresses capture to chance (**47–51%**) across the entire sweep.
  2. **No fidelity penalty appeared for `T-gauss` in this toy** (second half of H4): `T-gauss` matched `T-real` at optimal $t_h$ and even outperformed `T-real` at early handover (`log-SNR > -1` on `student_t`, `2.266` vs `2.312`) because centering on $\mu_a$ eliminates single-sibling mean bias while symmetric within-species tails are still well-approximated by $\Sigma_a$ + reverse denoising.
  3. On `student_t`, warm starts beat `T-noise` much more clearly (`~0.29` OT-$W_2$ reduction) than on `anisotropic` (`~0.04` $W_2$).
- **What is still unexplained:** Whether a `T-gauss` fidelity cost emerges on real ResNet features (CUB/AWA2), where class manifolds are non-symmetric and multi-modal rather than symmetric heavy-tailed clouds.

---

## Task G: Housekeeping & Proposed `PLAN.md` Section 6 Diff

1. **Seed counts in captions:** Added explicit seed counts to all updated figures ([phase1_task_b_budget.png](file:///C:/Users/ALOK/ZeroDiff/results/figures/phase1_task_b_budget.png), [phase1_toy_gate_v2.png](file:///C:/Users/ALOK/ZeroDiff/results/figures/phase1_toy_gate_v2.png), [phase1_task_f_nongaussian.png](file:///C:/Users/ALOK/ZeroDiff/results/figures/phase1_task_f_nongaussian.png)).
2. **Proposed `PLAN.md` Section 6 diff (NOT committed or applied pending your approval):**

```diff
--- a/PLAN.md
+++ b/PLAN.md
@@ -90,4 +90,5 @@
 - The score is exact (a closed-form mixture score), so no network is needed for the oracle. Also train the same MLP denoiser to check that learned and exact behaviour agree.
 - Hold out 1 species per family as unseen. Train the conditional denoiser on the seen species only.
 - **Measure:** the analytic split times (where the noised family/species components overlap; compute the TV or classification accuracy from the exact posteriors); the E-cls and E-com estimates; and the unseen-species sample quality (W2 distance to the true unseen Gaussian) versus t_h for all trunks.
-- **Gate:** the W2-versus-t_h curve for T-real and T-gauss has its minimum near the analytic species split, and beats T-noise. If not, debug before touching the real data.
+- **Gate:** for the learned denoiser, the W2-versus-t_h curve for T-real and T-gauss has its minimum near the analytic species split and beats T-noise. The oracle panel is expected to show a plateau near T-noise rather than a strong U-shape, since a perfect score needs no warm start; its role is to show the cost of handing over too late (high W2 for t_h << t_a). If not, debug before touching the real data.
```

---

## Conservative Phase 1 Gate Recommendation

**Recommendation: CONDITIONAL / PARTIAL PASS — Do not treat H2 as validated by `E-com` yet; proceed to Phase 2 only if we use `E-cls` as primary and treat `E-com` as broken/uncalibrated as currently parameterized.**

Reasons (conservative assessment):
1. **What passes cleanly:**
   - The core leakage/handover mechanism is verified: handing over too late (`t_h << t_a`) hurts both `W2` and `T-real` sibling capture (`~95% -> 50%`), while `T-gauss` eliminates sibling capture across all `t_h`.
   - **`E-cls` (`delta=0.05`) aligns directly with the empirical minimum** (`offset = +0.03` log-SNR for `T-real`, `+0.70` for `T-gauss`, 95% CIs cover `0`) and tracks the analytic Bayes split across $\delta \in [0.05, 0.15]$.
   - Under the converged denoiser (`1600ep, w=256`), warm starts still beat `T-noise` on `isotropic` (`0.734` vs `0.779`), `anisotropic` (`1.728` vs `1.766`), and strongly on `student_t` (`2.263` vs `2.551`).
2. **Where risks remain (why H2 and H4 are still fragile):**
   - **H2 is at risk from `E-cls` vs `E-com` disagreement:** `E-com` (`k=32, 29/32`) sits `+3.3` to `+4.0` log-SNR units too early (`t=343` vs `E-cls=797`, `analytic=878`), right in the sibling-leakage zone (`~78%` capture, `W2 > T-noise`). Before relying on `E-com` in Phase 3, we must decide whether to drop `E-com` (`11/12` is too strict) or test stochastic-reverse (`eta > 0`) / lower-threshold committor definitions on validation splits.
   - **Narrow converged gain on simple isotropic toy:** 93% of our original 400-epoch `W2` gain came from `T-noise` undertraining at high $t$; once converged, the isotropic `W2` improvement is small (`~0.045`, yielding a `6.71` log-SNR 1-SE plateau). Real 2048-d ResNet features (with non-linear class manifolds and far more classes) are where a real capacity bottleneck at high noise may or may not restore a sharper U-curve.
   - **H4 fidelity trade-off untested on asymmetric manifolds:** `T-gauss` paid no `W2` penalty on symmetric toy variants.

