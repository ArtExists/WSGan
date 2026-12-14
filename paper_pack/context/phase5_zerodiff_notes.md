# Phase 5: ZeroDiff feasibility notes (2026-12-14)

Source read: github.com/FouriYe/ZeroDiff_ICLR25, commit f34750d (cloned to data/external/, not committed).

## What the code does

- Two stages: `zerodiff_DRG_train.py` trains a generator of contrastive representations r (netR);
  `zerodiff_DFG_train.py` trains the feature generator netG (WGAN-GP critics on x_0, on (x_t, x_t+1) pairs,
  and on (x, r)), conditioned on attributes, r and the diffusion step. 300 epochs each, batch 64, width 4096.
- Diffusion is DDGAN-style with only **n_T = 4** steps (VP schedule, beta 0.1 to 20). Signal level per index:
  | index | sqrt(alpha_bar) | log-SNR |
  |---|---|---|
  | 0 | 0.9999 | +9.12 |
  | 1 | 0.7223 | +0.09 |
  | 2 | 0.2805 | -2.46 |
  | 3 | 0.0586 | -5.67 |
  | 4 | 0.0066 | -10.05 |
- Sampling (`sample_from_model`): x_4 ~ N(0, I), then either one step netG(z, a, r, x_4, t=3) -> x_0
  (default), or a 4-step progressive chain. **This is the T-noise start our trunk replaces.**
- Dependencies: PyTorch, NumPy, SciPy, scikit-learn only. Should run on Kaggle.

## Data it needs (not in xlsa17)

- `ce_ce.mat` (fine-tuned ResNet-101 features, cross-entropy) and `con_paco.mat` (PaCo contrastive features)
  per dataset, from the authors' Google Drive. The loader requires both. Fine-tuning used `trainval_loc`
  images only (FineTune/PACO/zsl/data/build_zsl.py), so it is inductive for the test split. It is **not**
  clean for our validation split: validation-unseen classes are inside trainval, so the features have seen them.
- CUB uses `sent` (1024-d sentence embeddings, Google Drive, file `sent_splits.mat`); AWA2 uses the 85-d attributes.

## Protocol problems to fix for a fair comparison

1. **Test-set model selection.** The reported numbers are the best test H over all evaluated epochs
   (every 5) and over several classifier variants (V, VS, C, VC, VCS, one-step and progressive). This selects
   on test classes. We must fix the epoch (final, 300) and the variant in advance.
2. Single fixed seed (CUB 3483, AWA2 9182). We need 5 seeds.
3. Validation mode in `datasets/image_util.py` is incomplete (returns no test-seen features).

## Integration plan (training unchanged; only the start of sampling changes)

- Train ZeroDiff once per seed. From the **same trained model**, sample unseen features with
  (a) T-noise: their default start, and (b) T-real: a seen-descendant feature of the nearest seen ancestor,
  forward-noised with ZeroDiff's own q_sample to the handover index, then their reverse chain from there.
  Paired comparison, same classifier and seeds; nothing is retrained.
- Handover index chosen **without tuning**: run our model-free E-cls on ZeroDiff's features and take the
  index whose log-SNR is closest to the split time (index 3 or 4). This tests the "predicted, not tuned"
  claim directly. Report the other index as a sensitivity row.
