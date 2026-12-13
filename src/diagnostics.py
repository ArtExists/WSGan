"""Diagnostics (sibling capture, diversity, NFE) and experiment CSV logging."""

import csv
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Union
import numpy as np
import torch


def nearest_seen_sibling_by_mean(
    target_mean: np.ndarray,
    seen_means_by_class: Dict[int, np.ndarray],
) -> int:
    """Return the seen class ID whose mean is closest in L2 distance to `target_mean`."""
    best_cid = None
    best_dist = float("inf")
    for cid in sorted(seen_means_by_class.keys()):
        dist = float(np.linalg.norm(target_mean - seen_means_by_class[cid]))
        if dist < best_dist:
            best_dist = dist
            best_cid = int(cid)
    if best_cid is None:
        raise ValueError("seen_means_by_class must not be empty.")
    return best_cid


@torch.no_grad()
def sibling_capture_rate(
    x_generated: torch.Tensor,
    seen_classifier: torch.nn.Module,
    src_y: Optional[Union[torch.Tensor, np.ndarray, int]] = None,
    trunk_seen_classes: Optional[Iterable[int]] = None,
    seen_classes: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    """Compute sibling capture diagnostics on GENERATED outputs (at t=0).

    - `exact_source_capture`: fraction of generated samples assigned by the
      seen-only classifier to `src_y` (per-sample source sibling for T-real,
      or nearest seen sibling by mean for T-gauss / T-noise).
    - `ancestor_capture`: fraction assigned to any class in `trunk_seen_classes`.
    """
    device = next(seen_classifier.parameters()).device
    logits = seen_classifier(x_generated.to(device))

    if seen_classes is not None:
        seen_arr = np.array(list(seen_classes), dtype=np.int64)
        sub_logits = logits[:, seen_arr]
        preds = seen_arr[torch.argmax(sub_logits, dim=-1).cpu().numpy()]
    else:
        preds = torch.argmax(logits, dim=-1).cpu().numpy()

    out: Dict[str, float] = {}
    if src_y is not None:
        if isinstance(src_y, (int, np.integer)):
            target_np = np.full(preds.shape, int(src_y), dtype=np.int64)
        elif isinstance(src_y, torch.Tensor):
            target_np = src_y.detach().cpu().numpy().astype(np.int64)
        else:
            target_np = np.asarray(src_y, dtype=np.int64)
        out["exact_source_capture"] = float(np.mean(preds == target_np))
    if trunk_seen_classes is not None:
        allowed = set(int(c) for c in trunk_seen_classes)
        out["ancestor_capture"] = float(np.mean([int(p) in allowed for p in preds]))
    return out


def diversity_ratio(x_synth: np.ndarray, x_real_unseen: np.ndarray) -> float:
    """Ratio of trace(Cov(x_synth)) to trace(Cov(x_real_unseen)). Test-analysis only."""
    if x_synth.shape[0] < 2 or x_real_unseen.shape[0] < 2:
        return float("nan")
    cov_s = np.cov(x_synth, rowvar=False)
    cov_r = np.cov(x_real_unseen, rowvar=False)
    tr_r = float(np.trace(cov_r))
    if tr_r <= 1e-12:
        return float("nan")
    return float(np.trace(cov_s)) / tr_r


def get_git_commit() -> str:
    import os

    if os.environ.get("WSGAN_COMMIT"):  # set by the Kaggle runner, where the code has no .git
        return os.environ["WSGAN_COMMIT"]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "nogit"
    except Exception:
        return "nogit"


def hash_config(config_dict: Dict[str, Any]) -> str:
    serialized = json.dumps(config_dict, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()[:10]


def log_experiment_result(
    results_csv: str,
    experiment_id: str,
    config_dict: Dict[str, Any],
    dataset: str,
    seed: int,
    metrics: Dict[str, Any],
) -> None:
    """Append one experiment row to `results/results.csv`."""
    path = Path(results_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0

    row = {
        "experiment_id": experiment_id,
        "git_commit": get_git_commit(),
        "config_hash": hash_config(config_dict),
        "dataset": dataset,
        "seed": seed,
        "metrics": json.dumps(metrics, sort_keys=True),
    }
    fieldnames = ["experiment_id", "git_commit", "config_hash", "dataset", "seed", "metrics"]
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
