"""Apply the minimal fixes the official ZeroDiff code (github.com/FouriYe/ZeroDiff_ICLR25, commit f34750d)
needs to run, plus final-epoch checkpoints for our fixed-epoch protocol. Training is not changed.

Usage: python scripts/zerodiff/patch_zerodiff.py <path to ZeroDiff checkout>

Fixes (each anchor must be found exactly once, otherwise the script stops):
1. DFG: the epoch loop reads `ZERODIFF.interval_recorder_sum` (the class, not the instance) -> AttributeError.
2. DFG: progressive sampling calls `.to(x_t.device)` before x_t exists -> UnboundLocalError.
3. DFG loads netR with key 'state_dict_G_con', but the DRG script saves 'state_dict_R' -> KeyError.
3b. DRG evaluation calls NumPy's `.copy()` on torch tensors -> AttributeError (now `.clone()`).
Additions:
4. Empty __init__.py in datasets/ and classifiers/: without them an installed package called `datasets`
   (HuggingFace, present on Kaggle) shadows ZeroDiff's folder and the import fails.
5. DRG and DFG save a '_final' checkpoint after the last epoch (the protocol fixes the epoch in advance;
   the original scripts only keep the epoch with the best test H).
6. DRG and DFG skip their own test evaluation entirely when --eval_interval exceeds --nepoch (our fixed-epoch
   modes). The original condition also fires at epoch 0 and at the last epoch, and the DFG evaluation (about 20
   classifiers) grows host RAM past Kaggle's 32 GB. Official mode (interval 1 / 5) is unchanged.
"""

import sys
from pathlib import Path

EVAL_OLD = "if epoch % opt.eval_interval == 0 or epoch == (opt.nepoch - 1):"
EVAL_NEW = "if opt.eval_interval <= opt.nepoch and (epoch % opt.eval_interval == 0 or epoch == (opt.nepoch - 1)):"
EDITS = {
    "zerodiff_DRG_train.py": [
        ("syn_unseen_feat = syn_unseen_con.copy()", "syn_unseen_feat = syn_unseen_con.clone()"),
        ("syn_seen_feat = syn_seen_con.copy()", "syn_seen_feat = syn_seen_con.clone()"),
        (EVAL_OLD, EVAL_NEW),
    ],
    "zerodiff_DFG_train.py": [
        ("ZERODIFF.interval_recorder_sum['criticD_train_real_x0']",
         "zerodiff.interval_recorder_sum['criticD_train_real_x0']"),
        ("_ts = torch.full((n_sample,), i, dtype=torch.int64).to(x_t.device)",
         "_ts = torch.full((n_sample,), i, dtype=torch.int64).to(self.device)"),
        ("self.netR.load_state_dict(netR_state_dict['state_dict_G_con'])",
         "self.netR.load_state_dict(netR_state_dict['state_dict_G_con'] if 'state_dict_G_con' in netR_state_dict "
         "else netR_state_dict['state_dict_R'])"),
        (EVAL_OLD, EVAL_NEW),
    ],
}
APPEND = {
    "zerodiff_DRG_train.py": "\nsave_model(zerodiff_drg.netR, model_save_name, '_final')\nprint('saved final DRG checkpoint', flush=True)\n",
    "zerodiff_DFG_train.py": "\nsave_zerodiff(zerodiff, model_save_name, '_final')\nprint('saved final DFG checkpoint', flush=True)\n",
}


def main(root: str) -> None:
    root = Path(root)
    for name, edits in EDITS.items():
        p = root / name
        s = p.read_text(encoding="utf-8")
        for old, new in edits:
            n = s.count(old)
            assert n == 1, f"{name}: anchor found {n} times: {old[:60]}"
            s = s.replace(old, new)
        p.write_text(s, encoding="utf-8")
    for name, tail in APPEND.items():
        p = root / name
        s = p.read_text(encoding="utf-8")
        if tail.strip() not in s:
            p.write_text(s.rstrip() + "\n" + tail, encoding="utf-8")
    for pkg in ("datasets", "classifiers"):
        (root / pkg / "__init__.py").touch()
    print(f"patched ZeroDiff at {root}")


if __name__ == "__main__":
    main(sys.argv[1])
