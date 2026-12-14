"""Shared helpers for Phase 3 scripts: config, checkpoint, tree and split loading."""

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import GZSLDatasetSplit, load_xlsa17_split
from src.diffusion import CosineSchedule
from src.gzsl import train_linear_classifier
from src.model import FeatureDenoiserMLP
from src.tree import ClassTree


def load_cfg(path: str) -> dict:
    with open(ROOT / path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(ROOT / cfg["train_config"], "r", encoding="utf-8") as f:
        cfg["train"] = yaml.safe_load(f)
    return cfg


def train_cfg(cfg: dict) -> dict:
    """The training config: cfg['train'] for a test/val config, or cfg itself for a training config."""
    return cfg.get("train", cfg)


def ds_name(cfg: dict) -> str:
    """Dataset name used in result and checkpoint file names (Phase 6 adds a suffix such as '_ft')."""
    return cfg["dataset"].lower() + train_cfg(cfg).get("name_suffix", "")


def feature_file(cfg: dict):
    f = train_cfg(cfg).get("feature_file")
    return None if f is None else str(ROOT / f)


def load_split_and_tree(cfg: dict) -> Tuple[GZSLDatasetSplit, ClassTree]:
    split = load_xlsa17_split(cfg["dataset"], mode=cfg["mode"], data_dir=str(ROOT / "data" / "xlsa17"),
                              feature_file=feature_file(cfg))
    tree = ClassTree.from_json(str(ROOT / cfg["tree"]))
    names = set(split.class_id_to_name.values())
    leaves = set(tree.leaves(tree.root))
    missing = names - leaves
    assert not missing, f"Classes missing from tree: {sorted(missing)[:5]} ..."
    return split, tree


def checkpoint_path(cfg: dict, seed: int) -> Path:
    t = cfg["train"]
    return ROOT / t.get("checkpoint_dir", "data/checkpoints") / f"{ds_name(t)}_{t['mode']}_seed{seed}.pt"


def load_denoiser(cfg: dict, seed: int, feat_dim: int, attr_dim: int, device: torch.device) -> FeatureDenoiserMLP:
    m = cfg["train"]["model"]
    model = FeatureDenoiserMLP(
        feature_dim=feat_dim,
        attr_dim=attr_dim,
        hidden_dim=m["hidden_dim"],
        n_blocks=m["n_blocks"],
        time_dim=m["time_dim"],
        attr_emb_dim=m["attr_emb_dim"],
        dropout=m.get("dropout", 0.0),
    ).to(device)
    ck = torch.load(checkpoint_path(cfg, seed), map_location=device, weights_only=False)
    rule = m.get("select_checkpoint", "final")
    key = "selected_state_dict" if ck.get("selected_state_dict") is not None else (
        "best_val_ema_state_dict" if rule == "best_val" else "ema_state_dict")
    model.load_state_dict(ck[key])
    print(f"Loaded {key} from {checkpoint_path(cfg, seed).name} "
          f"(epoch {ck.get('selected_epoch')}, rule {ck.get('selection_rule', rule)})", flush=True)
    model.eval()
    return model


def seen_names(split: GZSLDatasetSplit) -> List[str]:
    return [split.class_id_to_name[c] for c in split.seen_classes]


def required_split_nodes(split: GZSLDatasetSplit, tree: ClassTree) -> Dict[str, List[str]]:
    """Map each splitting node needed for generation -> the unseen classes that use it."""
    seen = set(seen_names(split))
    need: Dict[str, List[str]] = {}
    for u in split.unseen_classes:
        u_name = split.class_id_to_name[u]
        anc, _ = tree.deepest_seen_ancestor(u_name, seen)
        node = tree.nearest_splitting_ancestor(anc, seen)
        need.setdefault(node, []).append(u_name)
    return need


def child_labels_for_node(
    node: str, tree: ClassTree, split: GZSLDatasetSplit, x: torch.Tensor, y: torch.Tensor
) -> Tuple[torch.Tensor, np.ndarray, Dict[int, int]]:
    """Return (features, child index per sample, class_id -> child index) for a's seen descendants."""
    seen = set(seen_names(split))
    kids = tree.seen_children(node, seen)
    cls_to_child: Dict[int, int] = {}
    for ci, kid in enumerate(kids):
        for leaf in tree.seen_descendants(kid, seen):
            cls_to_child[split.class_name_to_id[leaf]] = ci
    ids = torch.tensor(sorted(cls_to_child), device=y.device)
    mask = torch.isin(y, ids)
    y_np = y[mask].cpu().numpy()
    child = np.array([cls_to_child[int(c)] for c in y_np], dtype=np.int64)
    return x[mask], child, cls_to_child


def train_seen_classifier(split: GZSLDatasetSplit, x: torch.Tensor, y: torch.Tensor, cfg: dict, seed: int):
    e = cfg["train"]["eval_t_noise"]
    return train_linear_classifier(
        x, y, num_classes=split.class_attrs.shape[0], epochs=e["clf_epochs"],
        batch_size=e["clf_batch_size"], lr=e["clf_lr"], weight_decay=e["clf_weight_decay"],
        seed=seed, device=x.device,
    )


def schedule_for(cfg: dict, device: torch.device) -> CosineSchedule:
    return CosineSchedule(T=cfg["train"]["diffusion"]["T"]).to(device)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        raise TypeError(type(o))

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=conv)
