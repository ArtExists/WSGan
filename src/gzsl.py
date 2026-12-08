"""GZSL softmax linear classifier, evaluation metrics, and test-leakage guards."""

from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import wilcoxon


def assert_no_test_leakage(
    train_classes: Iterable[int],
    val_classes: Iterable[int],
    test_unseen_classes: Iterable[int],
) -> None:
    """Assert that held-out test unseen classes never enter training or validation tuning."""
    test_set = set(int(c) for c in test_unseen_classes)
    train_set = set(int(c) for c in train_classes)
    val_set = set(int(c) for c in val_classes)

    train_overlap = train_set & test_set
    val_overlap = val_set & test_set
    assert not train_overlap, f"Test unseen classes leaked into training: {sorted(train_overlap)}"
    assert not val_overlap, f"Test unseen classes leaked into tuning/validation: {sorted(val_overlap)}"


def compute_per_class_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: Sequence[int],
) -> Dict[int, float]:
    """Compute per-class top-1 accuracy for each class ID in `classes`."""
    accs: Dict[int, float] = {}
    for c in classes:
        mask = y_true == c
        if not np.any(mask):
            raise ValueError(f"Class {c} has 0 ground-truth samples.")
        accs[int(c)] = float(np.mean(y_pred[mask] == c))
    return accs


def compute_gzsl_metrics(
    seen_y_true: np.ndarray,
    seen_y_pred: np.ndarray,
    unseen_y_true: np.ndarray,
    unseen_y_pred_gzsl: np.ndarray,
    seen_classes: Sequence[int],
    unseen_classes: Sequence[int],
    unseen_y_pred_zsl: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute S (seen), U (unseen), H (harmonic mean), and optionally ZSL top-1."""
    per_seen = compute_per_class_accuracy(seen_y_true, seen_y_pred, seen_classes)
    per_unseen = compute_per_class_accuracy(unseen_y_true, unseen_y_pred_gzsl, unseen_classes)

    s_acc = float(np.mean(list(per_seen.values())))
    u_acc = float(np.mean(list(per_unseen.values())))
    h_acc = (2.0 * s_acc * u_acc / (s_acc + u_acc)) if (s_acc + u_acc) > 0.0 else 0.0

    out = {"S": s_acc, "U": u_acc, "H": h_acc}
    if unseen_y_pred_zsl is not None:
        per_zsl = compute_per_class_accuracy(unseen_y_true, unseen_y_pred_zsl, unseen_classes)
        out["ZSL"] = float(np.mean(list(per_zsl.values())))
    return out


class LinearSoftmaxClassifier(nn.Module):
    """Single-layer linear softmax classifier following the f-CLSWGAN evaluation protocol."""

    def __init__(self, in_dim: int, num_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def train_linear_classifier(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    num_classes: int,
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    seed: int = 0,
    device: Optional[torch.device] = None,
) -> LinearSoftmaxClassifier:
    """Train a linear softmax classifier on (real seen + synthetic unseen) features."""
    torch.manual_seed(seed)
    if device is None:
        device = x_train.device

    x_tr = x_train.to(device)
    y_tr = y_train.long().to(device)

    clf = LinearSoftmaxClassifier(x_tr.shape[1], num_classes).to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    n = x_tr.shape[0]
    gen = torch.Generator(device=device).manual_seed(seed)

    clf.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            logits = clf(x_tr[idx])
            loss = criterion(logits, y_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    clf.eval()
    return clf


@torch.no_grad()
def evaluate_linear_classifier(
    clf: LinearSoftmaxClassifier,
    x_seen_test: torch.Tensor,
    y_seen_test: np.ndarray,
    x_unseen_test: torch.Tensor,
    y_unseen_test: np.ndarray,
    seen_classes: Sequence[int],
    unseen_classes: Sequence[int],
) -> Tuple[Dict[str, float], Dict[int, float]]:
    """Evaluate GZSL (S, U, H) and ZSL (unseen-restricted) metrics."""
    device = next(clf.parameters()).device
    logits_s = clf(x_seen_test.to(device)).cpu().numpy()
    logits_u = clf(x_unseen_test.to(device)).cpu().numpy()

    pred_s = np.argmax(logits_s, axis=1)
    pred_u_gzsl = np.argmax(logits_u, axis=1)

    # ZSL: restrict argmax to unseen_classes
    unseen_arr = np.array(list(unseen_classes), dtype=np.int64)
    pred_u_zsl = unseen_arr[np.argmax(logits_u[:, unseen_arr], axis=1)]

    metrics = compute_gzsl_metrics(
        seen_y_true=y_seen_test,
        seen_y_pred=pred_s,
        unseen_y_true=y_unseen_test,
        unseen_y_pred_gzsl=pred_u_gzsl,
        seen_classes=seen_classes,
        unseen_classes=unseen_classes,
        unseen_y_pred_zsl=pred_u_zsl,
    )
    per_unseen = compute_per_class_accuracy(y_unseen_test, pred_u_gzsl, unseen_classes)
    return metrics, per_unseen


def bootstrap_ci_over_classes(
    values_a: np.ndarray,
    values_b: Optional[np.ndarray] = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Compute mean and (1-alpha) bootstrap CI over class-level scores (or a - b)."""
    rng = np.random.default_rng(seed)
    diff = values_a if values_b is None else (values_a - values_b)
    n = len(diff)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = np.mean(diff[idx])
    lo = float(np.quantile(boots, alpha / 2.0))
    hi = float(np.quantile(boots, 1.0 - alpha / 2.0))
    return float(np.mean(diff)), lo, hi


def paired_wilcoxon_seeds(scores_a: Sequence[float], scores_b: Sequence[float]) -> float:
    """Two-sided paired Wilcoxon signed-rank test p-value across seeds."""
    stat, p_val = wilcoxon(scores_a, scores_b)
    return float(p_val)

