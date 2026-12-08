"""Feature preprocessing and xlsa17 dataset loading utilities."""

from typing import Dict, Tuple
import numpy as np
import torch


class FeatureScaler:
    """L2-normalize features, then standardize per dimension using seen-train stats only."""

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None

    def _l2_norm(self, x: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.maximum(norms, self.eps)

    def fit(self, x_seen_train: np.ndarray) -> "FeatureScaler":
        xn = self._l2_norm(x_seen_train.astype(np.float32))
        self.mean = xn.mean(axis=0, keepdims=True)
        self.std = np.maximum(xn.std(axis=0, keepdims=True), self.eps)
        return self

    def transform(self, x: np.ndarray) -> torch.Tensor:
        if self.mean is None or self.std is None:
            raise RuntimeError("FeatureScaler must be fitted on seen-train features first.")
        xn = self._l2_norm(x.astype(np.float32))
        z = (xn - self.mean) / self.std
        return torch.from_numpy(z.astype(np.float32))


from typing import Optional

