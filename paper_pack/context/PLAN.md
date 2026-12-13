# Project plan: Seen Trunk, Unseen Branch

Paste this whole file into Claude Code as the project brief. Save it in the repo as PLAN.md.

## 0. Instructions for Claude Code

- You are helping me (a solo researcher) build one paper end to end. I have no paid compute and no paid APIs. GPU work runs on the Kaggle free tier. Everything else runs locally on CPU. Large files go on my 1 TB external drive.
- Work phase by phase (Section 7). At the end of each phase, stop and show me the gate result before you start the next phase.
- Never invent a number, a dataset URL, a citation or a result. If something can't be downloaded or verified, say so and ask me.
- Never tune anything on test classes. Tune only on the validation classes taken from the seen classes.
- Every experiment gets a config file, a fixed seed list, and a results row appended to `results/results.csv` (columns: experiment id, git commit, config hash, dataset, seed, metrics).
- Prefer small, readable PyTorch code. No frameworks beyond PyTorch, NumPy, SciPy, scikit-learn, pandas, matplotlib and nltk unless you ask me first.

## 1. The paper in one paragraph

Diffusion models decide coarse class identity before fine identity: at high noise, sibling classes are indistinguishable. So for an unseen class u, the noised distribution of its nearest seen relatives is already a valid starting point for u's samples above the noise level where those siblings split. **Method:** for each unseen class, find its deepest ancestor a in the class tree that has seen descendants. Take seen-descendant features of a, forward-noise them to a's split time t_a, then run an attribute-conditioned reverse diffusion from t_a to 0 using u's attributes. Train the usual GZSL classifier on real seen features plus these synthetic unseen features. Prior diffusion ZSL work (ZeroDiff) starts unseen generation from pure noise. The closest warm start (ZeroDiff++ by Ye et al., DiffGen) re-noises unlabeled *test* features (transductive) at a step chosen by ablation. Our method is inductive, and its handover point is set by a measured split time, not by tuning.

**Closest prior (must be positioned carefully):** HGAN (Zhang, Li & Niu, "Hierarchical Feature Generating Network for Zero-Shot Learning by Knowledge Graph", LNNS 283, 2022, doi 10.1007/978-3-030-80119-9_55) already generates coarse-to-fine along a class tree. Each level's feature is (1 − α)·G_l(z, a_l) + α·(the generated parent feature), and α = 0.75 is tuned. Too high an α erased the differences between siblings. HGAN is a WGAN, is transductive (it iteratively recomputes unseen node features from pseudo-labelled test samples), and its parent features are generated, not real.

**Our claim is therefore NOT "first to generate coarse-to-fine from the parent".** It is:
1. Diffusion time replaces the tuned mixing weight α as the handover axis, and the handover point is *predicted* from the measured split time (H2 is the headline test).
2. The trunk is real seen-descendant data, noised, which is exact under the split-time argument, instead of a generated parent.
3. The setting is fully inductive.
4. The theory makes testable predictions (H2, H3, H5) that HGAN's design does not.

**Working title:** "Seen Trunk, Unseen Branch: Hierarchy-Timed Warm Starts for Diffusion-Based Zero-Shot Learning"

## 2. Hypotheses (each one becomes a figure or table)

- **H1 (main):** at equal generator, attributes and classifier, starting at t_a from seen-relative features beats starting from pure noise on GZSL harmonic mean H (CUB, AWA2; SUN if a tree is available).
- **H2 (timing):** as a function of handover time t_h, H is unimodal, and its peak lies near the estimated t_a, not at an arbitrary step.
- **H3 (depth):** the per-class gain over pure noise grows with the depth of the nearest seen ancestor (genus > family > order > root).
- **H4 (leakage):** a real-sibling trunk leaks sibling identity at handover times that are too late (t_h << t_a). A Gaussian trunk reduces that leakage at some cost in fidelity.
- **H5 (toy check):** on a synthetic hierarchical Gaussian mixture with an exact score function, the same effects appear, and t_a matches the analytically computable split.

**Kill criterion:** if H1 fails on both CUB and AWA2 for every handover time and both trunk types after Phase 3, stop. We then reframe as an analysis paper ("when do seen relatives help diffusion ZSL?") using the H2–H5 results.

## 3. Data

1. **Standard GZSL benchmark:** Xian et al. "proposed splits" (xlsa17). It includes ResNet-101 features (`res101.mat`, 2048-d) and `att_splits.mat` (attributes, `trainval_loc`, `train_loc`, `val_loc`, `test_seen_loc`, `test_unseen_loc`) for CUB, AWA2 and SUN. It was historically hosted on an MPI server. Find a working copy (official link, or a Kaggle dataset mirror), verify the class counts (CUB 150/50, AWA2 40/10, SUN 645/72) and the array shapes, and record the checksums. If you can't find it, stop and ask me.
2. **Class trees:**
   - **CUB:** use the ornithological hierarchy from Chen et al., "Fine-grained representation learning and recognition by exploiting hierarchical semantic embedding" (ACM MM 2018): 13 orders, 37 families, 122 genera, 200 species. HGAN used the same tree. Find their released label files. If they can't be found, rebuild the tree from the species names, check the counts match 13/37/122, and mark the rows for me to verify.
   - **AWA2:** HGAN built a taxonomy with 10 orders, 25 genera and 50 species. Rebuild an equivalent from animal taxonomy (WordNet via nltk as a starting point, corrected to biological order and genus). Save the mapping and let me check it.
   - **SUN:** optional. Use it only if a verified scene hierarchy is found.
   - Save each tree as `trees/<dataset>.json`: node → parent, plus depth.
3. **Validation protocol:** use `train_loc` as seen-train and `val_loc` as validation-unseen for all tuning (guidance scale, steps, t_h offsets, classifier settings). Final numbers use `trainval_loc` versus `test_unseen_loc`, with settings frozen.

## 4. Method details

### 4.1 Feature diffusion model
- **Preprocessing:** L2-normalize the ResNet features, then standardize per dimension using seen-train statistics only.
- **Denoiser:** an MLP ε-predictor with input [x_t, sinusoidal(t), attr_emb]. Start with 4 residual blocks at width 1024, SiLU activations, LayerNorm. Attributes go through a 2-layer MLP embedding.
- **Schedule:** cosine, T = 1000 for training. Sample with DDIM (50 steps, also try 25).
- **Classifier-free guidance:** drop attributes with p = 0.1 during training, and tune the guidance scale w ∈ {0, 1, 2, 4} on validation.
- **Training:** seen-train features only. AdamW at 1e-4, batch 512, EMA 0.999. Train until the validation denoising loss plateaus.

### 4.2 Split time t_a for a tree node a (three estimators, cheapest first)
- **(E-cls):** for each candidate t on a grid (e.g. 30 levels evenly spaced in log-SNR), noise the seen-descendant features of a's children to t and fit a logistic regression on "which child?". Use 5-fold balanced accuracy. Define t_a as the smallest t at which balanced accuracy stays at or below chance + δ for all larger t. Set δ = 0.05 and report sensitivity to δ.
- **(E-com), the committor:** take a seen-descendant feature x of child c, noise it to t, and run the reverse process from t with null (unconditional) attributes, k = 12 times. Classify each output with a seen-class softmax classifier mapped to a's children. A point is "decided" if at least 11 of 12 restarts land in c. t_a is the median noise above which points are undecided.
- **(E-ent):** optional, if time allows. Denoiser-based entropy, following Handke et al. (ICML 2026).
- Nodes with fewer than 2 seen children inherit the split time of their nearest ancestor that has one.

### 4.3 Trunks (how x_{t_h} is drawn for an unseen class u with ancestor a)
- **T-real:** pick a seen-descendant feature x_s of a uniformly at random, then set x_{t_h} = sqrt(ᾱ) x_s + sqrt(1−ᾱ) ε.
- **T-gauss:** fit μ_a and a Ledoit-Wolf shrinkage covariance Σ_a on a's seen descendants. Draw x_{t_h} ~ N(sqrt(ᾱ) μ_a, ᾱ Σ_a + (1−ᾱ) I), with a fresh draw each time.
- **T-noise (baseline):** x_T ~ N(0, I), with the full reverse process.
- **Ablation, T-real-sim:** pick x_s from the seen descendant whose attributes are closest to u's (cosine). This links to retrieval and to RA-Attr.
- **Handover time:** t_h = t_a × s with s ∈ {0.5, 0.75, 1, 1.25, 1.5, 2}, measured on the log-SNR scale. Also run a full grid of absolute t for the H2 curve.
- Then run DDIM from t_h to 0 conditioned on attr(u), with guidance w.

### 4.4 GZSL classifier and metrics
- Generate N synthetic features per unseen class (N ∈ {100, 300, 1000}, tuned on validation). Train a softmax linear classifier on real seen plus synthetic unseen features, following the f-CLSWGAN protocol.
- **Report:** ZSL top-1 (per-class mean on unseen), plus GZSL U, S and H. Use 5 seeds and report mean ± std. Add bootstrap 95% CIs over classes for the main comparisons, and a paired test across seeds (Wilcoxon) for H1.
- **Diagnostics:**
  - **Sibling-capture rate:** the share of u's synthetic features that a seen-only classifier assigns to the seen class the trunk came from.
  - **Diversity:** the ratio of the trace of the synthetic covariance to the real unseen covariance. Compute it at test time only for analysis, never for tuning.
  - **Compute:** network evaluations per synthetic sample.

## 5. Baselines

1. **Same generator with T-noise.** This is the core control, and everything else in the model is identical.
2. **f-CLSWGAN:** re-run from public code if it runs on our features; otherwise quote the published numbers, marked as quoted.
3. **ZeroDiff (ICLR 2025):** official code at github.com/FouriYe/ZeroDiff_ICLR25. If it runs on Kaggle, add our trunk to its generation step (replace v_T ~ N(0, I) with the trunk at t_h) as a second, stronger result. Otherwise quote the published numbers.
4. **HGAN-style α-mix inside our generator (key ablation):** generate the parent-node feature with our diffusion model, then the child feature, and mix them as (1 − α)·child + α·parent, with α tuned on validation. This tests "a tuned mixing weight" against "a predicted handover time" with everything else held fixed. HGAN's own numbers (CUB GZSL H 52.5, AWA2 H 64.3, SUN H 34.8) come from a transductive setting. Quote them only in a separately marked "transductive" block, never in the main inductive table.
5. **Published reference rows** (quoted, not re-run): recent GZSL methods on the same splits. Verify every number against the source paper.

## 6. Synthetic toy (Phase 1, CPU only)

- **Data:** a 3-level hierarchical Gaussian mixture in d = 64. Root → 4 "families" (means separated by Δ1) → 3 "species" each (separated by Δ2 < Δ1), with isotropic within-species noise. Give each species an "attribute" vector equal to its one-hot family plus its species offset direction (or a random linear map of the mean).
- The score is exact (a closed-form mixture score), so no network is needed for the oracle. Also train the same MLP denoiser to check that learned and exact behaviour agree.
- Hold out 1 species per family as unseen. Train the conditional denoiser on the seen species only.
- **Measure:** the analytic split times (where the noised family/species components overlap; compute the TV or classification accuracy from the exact posteriors); the E-cls and E-com estimates; and the unseen-species sample quality (W2 distance to the true unseen Gaussian) versus t_h for all trunks.
- **Gate:** for the learned denoiser, the W2-versus-t_h curve for T-real and T-gauss has its minimum near the analytic species split and beats T-noise in a paired test across seeds (Wilcoxon, at least 10 seeds), with the denoiser trained to convergence (the gap must be re-measured at a larger training budget to confirm it does not vanish). The oracle panel is expected to show a plateau near T-noise rather than a strong U-shape, since a perfect score needs no warm start; its role is to show the cost of handing over too late (high W2 for t_h << t_a). If not, debug before touching the real data.

## 7. Phases, gates and rough timing

| Phase | Work | Gate (stop and show me) |
|---|---|---|
| 1 (week 1) | Repo skeleton, toy GMM, exact score, trunks, split estimators | Toy gate from Section 6 passes; plots saved |
| 2 (week 2) | Download and verify xlsa17; build and check the CUB and AWA2 trees; data loaders; train the feature diffusion model on CUB `train_loc` | Data checks pass; tree files approved by me; validation denoising loss curve; T-noise validation H in a sensible range |
| 3 (weeks 3–4) | Split times (E-cls, E-com); handover sweep on validation; pick w, N, s on validation; then the final CUB and AWA2 runs, 5 seeds | H1 result table; H2 curves. Kill criterion check |
| 4 (week 5) | Depth stratification (H3), sibling capture and the Gaussian trunk (H4), T-real-sim ablation, compute | All figures drafted |
| 5 (week 6) | ZeroDiff integration (if feasible); SUN (if a tree exists) | Extra table rows or a documented reason they were dropped |
| 6 (weeks 7–8) | Writing | Full draft |

## 8. Repo layout

```
seen-trunk-zsl/
  PLAN.md
  configs/            # one YAML per experiment
  data/               # symlink to external drive; never commit data
  trees/              # cub.json, awa2.json (+ provenance notes)
  src/
    data.py           # xlsa17 loading, splits, normalization
    tree.py           # tree utils: ancestors, depth, seen-descendant sets
    diffusion.py      # schedule, q_sample, DDIM sampler, CFG
    model.py          # MLP denoiser
    split_time.py     # E-cls, E-com (E-ent optional)
    trunks.py         # T-real, T-gauss, T-noise, T-real-sim
    generate.py       # synthesize unseen features
    gzsl.py           # softmax classifier, U/S/H, per-class acc
    toy_gmm.py        # exact-score hierarchical GMM
    diagnostics.py    # sibling capture, diversity, NFE
  scripts/            # train.py, sweep.py, run_final.py, make_figures.py
  kaggle/             # notebook wrappers that call scripts/ (GPU runs)
  results/            # results.csv, figures/
  tests/              # unit tests: q_sample stats, DDIM on toy, metric correctness
```

Write tests first for: forward-noise mean and variance; a DDIM round trip on the toy model with the exact score; that per-class accuracy and H match a hand-computed example; and that no test-class index ever enters training or tuning (assert in the code).

## 9. Figures and tables for the paper

1. **Fig 1:** schematic. A class tree with a shared trunk up to t_a, branching to seen and unseen leaves.
2. **Fig 2:** toy results. W2 versus t_h for the three trunks, with the analytic split marked.
3. **Table 1:** main GZSL results (CUB, AWA2, [SUN]), with U/S/H for T-noise, T-real and T-gauss, plus the baselines.
4. **Fig 3:** H versus handover time, with t_a from E-cls and E-com marked (H2).
5. **Fig 4:** gain versus ancestor depth (H3).
6. **Fig 5:** sibling-capture rate and diversity versus t_h (H4).
7. **Table 2:** ablations: split-time estimator, trunk type, T-real-sim, guidance scale, N.
8. **Appendix:** tree construction, compute (NFE and wall-clock), and seeds.

## 10. Related work to cite (verify every one before citing)

- **Diffusion ZSL:** ZeroDiff (Ye et al., ICLR 2025, arXiv 2406.02929); ZeroDiff++ (Ye et al., arXiv 2602.12401; DiffGen is the transductive warm start); ZeroDiff++ (Li et al., CVPR Findings 2026, doi 10.1109/cvprf71909.2026.00672).
- **Generative ZSL:** f-CLSWGAN (Xian et al., CVPR 2018, doi 10.1109/cvpr.2018.00581). Benchmark: Xian et al., TPAMI 2019 (doi 10.1109/tpami.2018.2857768).
- **Hierarchy in generative ZSL:** HGAN, Zhang et al. 2022 (doi 10.1007/978-3-030-80119-9_55), which is the closest prior work: discuss it in the intro, not just in related work. CUB tree: Chen et al., ACM MM 2018 (find the DOI); Xiang et al. 2021, MKFNet (arXiv 2102.11566); Xie et al. 2021, taxonomy regularization (doi 10.1016/j.neunet.2021.02.009).
- **Split and commitment theory and measurement:**
  - Tseng et al., branched diffusion (arXiv 2212.10777)
  - Biroli et al. 2024 (doi 10.1038/s41467-024-54281-3)
  - Achilli et al. 2026 (arXiv 2602.04404)
  - Sclocchi et al. 2025 (doi 10.1073/pnas.2408799121)
  - Khilar 2026, committor (arXiv 2610.05645)
  - Handke et al. 2026, entropy (arXiv 2602.09651)
  - Li & Chen, critical windows (arXiv 2403.01633)
- **Warm starts:** SDEdit; Warm-Start Diffusion (arXiv 2507.09212).

## 11. Risks and what to do

- **Trees are noisy or shallow for many unseen classes:** report the depth distribution up front, and make the depth analysis a feature.
- **Leakage (H4) dominates:** prefer T-gauss, or push t_h earlier; report the trade-off honestly.
- **The gain is small on AWA2 (only 10 unseen classes):** lean on CUB and the toy model, and give AWA2 confidence intervals.
- **Kaggle time limits:** keep each run under ~1 h, checkpoint everything, and resume from checkpoints.
- **Tuning leakage:** asserts in the code; the final configs are frozen in git before the test runs.
- **A reviewer says "this is HGAN with diffusion":** the answer is the α-mix ablation, plus H2, where the predicted handover lands at the empirical optimum without tuning, plus the inductive setting. If H2 fails (the optimum is far from t_a), the novelty argument is weak. Treat that as part of the kill criterion.
