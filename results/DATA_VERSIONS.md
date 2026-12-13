# xlsa17 data versions

- **Phase 1–2 rows** in `results.csv` (commits up to 619df4f) used the split files whose hashes are in
  `trees/xlsa17_checksums.json`. Those `att_splits.mat` files are not the current v2.0 release
  (sizes 496,618 / 156,278 / 291,128 bytes); most likely the original v1 split files.
- **Phase 3 onwards** uses Proposed Splits **v2.0** from the official MPI link, hashes in
  `trees/xlsa17_v2_checksums.json`. The `res101.mat` feature files are byte-identical across both.
- Consequence: Phase 2 T-noise numbers are not directly comparable to Phase 3 numbers. The CUB
  val model and T-noise baseline were re-run on v2.0 (`phase3_cub_val_train_*` rows).
- **Validation seen split changed with v2.0.** In the v1 files `train_loc` overlapped `test_seen_loc`,
  and the loader used that overlap as held-out seen images. In v2.0 `train_loc` is a subset of
  `trainval_loc` and shares no images with `test_seen_loc`, so `src/data.py` now holds out a fixed
  stratified 20% of each `train_loc` class (seed 12345) as the seen-val set. 20% matches
  |test_seen_loc| / |trainval_loc + test_seen_loc| on CUB (1764 / 8821). No test-split image is used for tuning.
