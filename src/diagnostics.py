"""Diagnostics (sibling capture, diversity, NFE) and experiment CSV logging."""

import csv
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, Optional
import numpy as np
import torch


@torch.no_grad()
def sibling_capture_rate(
    x_synth: torch.Tensor,
    seen_classifier: torch.nn.Module,
    src_y: Optional[torch.Tensor] = None,
    trunk_seen_classes: Optional[Iterable[int]] = None,
) -> Dict[str, float]:
    """Compute sibling capture diagnostics using a seen-only classifier.

    - `exact_source_capture`: share assigned to the exact seen class `src_y` each
      trunk sample came from (applicable to T-real / T-real-sim).
    - `ancestor_capture`: share assigned to any seen descendant of the trunk
      ancestor `trunk_seen_classes`.
    """
    device = next(seen_classifier.parameters()).device
    logits = seen_classifier(x_synth.to(device))
    preds = torch.argmax(logits, dim=-1).cpu().numpy()

    out: Dict[str, float] = {}
    if src_y is not None:
        src_np = src_y.detach().cpu().numpy()
        out["exact_source_capture"] = float(np.mean(preds == src_np))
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

