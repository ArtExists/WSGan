"""Feature preprocessing and xlsa17 dataset loading utilities."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import scipy.io as sio
import torch

from src.gzsl import assert_no_test_leakage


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


@dataclass
class GZSLDatasetSplit:
    dataset: str
    mode: str
    x_seen_train: torch.Tensor
    y_seen_train: torch.Tensor
    x_seen_test: torch.Tensor
    y_seen_test: np.ndarray
    x_unseen_test: torch.Tensor
    y_unseen_test: np.ndarray
    seen_classes: List[int]
    unseen_classes: List[int]
    class_attrs: torch.Tensor
    class_id_to_name: Dict[int, str]
    class_name_to_id: Dict[str, int]
    scaler: FeatureScaler


def load_xlsa17_split(
    dataset: str,
    mode: str = "val",
    data_dir: str = "data/xlsa17",
    normalize: bool = True,
) -> GZSLDatasetSplit:
    """Load an xlsa17 dataset split ('CUB', 'AWA2', or 'SUN').

    Modes:
      - 'val': seen_train = train_loc & trainval_loc, seen_test = train_loc & test_seen_loc,
               unseen_test = val_loc. Asserts zero overlap with test_unseen_loc.
      - 'test': seen_train = trainval_loc, seen_test = test_seen_loc,
                unseen_test = test_unseen_loc.
    """
    if mode not in ("val", "test"):
        raise ValueError(f"Unknown mode: {mode}")

    ds_path = Path(data_dir) / dataset
    res = sio.loadmat(str(ds_path / "res101.mat"))
    att = sio.loadmat(str(ds_path / "att_splits.mat"))

    features = res["features"].T.astype(np.float32)  # (N, 2048)
    labels = res["labels"].ravel().astype(np.int64) - 1  # 0-based class IDs
    attrs = att["att"].T.astype(np.float32)  # (C, A)
    names = [str(x[0][0]) for x in att["allclasses_names"]]

    def get_loc(k: str) -> np.ndarray:
        return att[k].ravel().astype(np.int64) - 1

    trainval_loc = get_loc("trainval_loc")
    test_seen_loc = get_loc("test_seen_loc")
    test_unseen_loc = get_loc("test_unseen_loc")
    train_loc = get_loc("train_loc")
    val_loc = get_loc("val_loc")

    test_unseen_classes = np.unique(labels[test_unseen_loc]).tolist()

    if mode == "val":
        tv_set = set(trainval_loc.tolist())
        ts_set = set(test_seen_loc.tolist())
        seen_train_idx = np.array([i for i in train_loc if i in tv_set], dtype=np.int64)
        seen_test_idx = np.array([i for i in train_loc if i in ts_set], dtype=np.int64)
        unseen_test_idx = val_loc

        seen_classes = sorted(np.unique(labels[seen_train_idx]).tolist())
        unseen_classes = sorted(np.unique(labels[unseen_test_idx]).tolist())
        assert_no_test_leakage(seen_classes, unseen_classes, test_unseen_classes)
        assert set(seen_classes) == set(np.unique(labels[seen_test_idx]).tolist())
    else:
        seen_train_idx = trainval_loc
        seen_test_idx = test_seen_loc
        unseen_test_idx = test_unseen_loc
        seen_classes = sorted(np.unique(labels[seen_train_idx]).tolist())
        unseen_classes = sorted(np.unique(labels[unseen_test_idx]).tolist())

    assert not (set(seen_train_idx.tolist()) & set(seen_test_idx.tolist()))
    assert not (set(seen_train_idx.tolist()) & set(unseen_test_idx.tolist()))
    assert not (set(seen_test_idx.tolist()) & set(unseen_test_idx.tolist()))

    scaler = FeatureScaler()
    if normalize:
        scaler.fit(features[seen_train_idx])
        x_seen_train = scaler.transform(features[seen_train_idx])
        x_seen_test = scaler.transform(features[seen_test_idx])
        x_unseen_test = scaler.transform(features[unseen_test_idx])
    else:
        x_seen_train = torch.from_numpy(features[seen_train_idx])
        x_seen_test = torch.from_numpy(features[seen_test_idx])
        x_unseen_test = torch.from_numpy(features[unseen_test_idx])

    id_to_name = {i: n for i, n in enumerate(names)}
    name_to_id = {n: i for i, n in enumerate(names)}

    return GZSLDatasetSplit(
        dataset=dataset,
        mode=mode,
        x_seen_train=x_seen_train,
        y_seen_train=torch.from_numpy(labels[seen_train_idx]),
        x_seen_test=x_seen_test,
        y_seen_test=labels[seen_test_idx],
        x_unseen_test=x_unseen_test,
        y_unseen_test=labels[unseen_test_idx],
        seen_classes=seen_classes,
        unseen_classes=unseen_classes,
        class_attrs=torch.from_numpy(attrs),
        class_id_to_name=id_to_name,
        class_name_to_id=name_to_id,
        scaler=scaler,
    )
