"""Class-hierarchy tree utilities: ancestors, depths, and seen-descendant sets."""

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple


class ClassTree:
    """Tree mapping node -> {parent, depth} with helper queries for ZSL splits."""

    def __init__(self, nodes: Dict[str, dict]) -> None:
        self.nodes: Dict[str, dict] = {
            str(k): {"parent": v["parent"], "depth": int(v["depth"])}
            for k, v in nodes.items()
        }
        self.children: Dict[str, List[str]] = defaultdict(list)
        self.root: Optional[str] = None
        for name, info in self.nodes.items():
            parent = info["parent"]
            if parent is None:
                self.root = name
            else:
                self.children[parent].append(name)

        self._leaf_cache: Dict[str, List[str]] = {}
        for name in self.nodes:
            self._leaf_cache[name] = self._collect_leaves(name)

    @classmethod
    def from_json(cls, path: str) -> "ClassTree":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "nodes" in data:
            return cls(data["nodes"])
        return cls(data)

    def to_json(self, path: str, metadata: Optional[dict] = None) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        payload = {"nodes": self.nodes}
        if metadata:
            payload["metadata"] = metadata
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def _collect_leaves(self, node: str) -> List[str]:
        kids = self.children.get(node, [])
        if not kids:
            return [node]
        leaves: List[str] = []
        for k in kids:
            leaves.extend(self._collect_leaves(k))
        return leaves

    def depth(self, node: str) -> int:
        return self.nodes[node]["depth"]

    def parent(self, node: str) -> Optional[str]:
        return self.nodes[node]["parent"]

    def ancestors(self, node: str, include_self: bool = False) -> List[str]:
        """Return ancestors from node up to root."""
        res: List[str] = [node] if include_self else []
        cur = self.parent(node)
        while cur is not None:
            res.append(cur)
            cur = self.parent(cur)
        return res

    def leaves(self, node: str) -> List[str]:
        return list(self._leaf_cache[node])

    def seen_descendants(self, node: str, seen_classes: Iterable[str]) -> List[str]:
        seen_set = set(seen_classes)
        return [leaf for leaf in self._leaf_cache[node] if leaf in seen_set]

    def seen_children(self, node: str, seen_classes: Iterable[str]) -> List[str]:
        """Return direct children of `node` that have at least one seen descendant."""
        seen_set = set(seen_classes)
        return [
            c
            for c in self.children.get(node, [])
            if any(lf in seen_set for lf in self._leaf_cache[c])
        ]

    def deepest_seen_ancestor(
        self, unseen_class: str, seen_classes: Iterable[str]
    ) -> Tuple[str, int]:
        """Return (ancestor_name, depth) for the deepest ancestor with >=1 seen descendant."""
        seen_set = set(seen_classes)
        for anc in self.ancestors(unseen_class, include_self=False):
            if any(lf in seen_set for lf in self._leaf_cache[anc]):
                return anc, self.depth(anc)
        raise ValueError(f"No ancestor with seen descendants found for {unseen_class}")

    def nearest_splitting_ancestor(
        self, node: str, seen_classes: Iterable[str]
    ) -> str:
        """Return `node` if it has >=2 seen children, else its nearest ancestor that does."""
        cur: Optional[str] = node
        seen_set: Set[str] = set(seen_classes)
        while cur is not None:
            if len(self.seen_children(cur, seen_set)) >= 2:
                return cur
            cur = self.parent(cur)
        if self.root is not None:
            return self.root
        raise ValueError(f"No splitting ancestor found for {node}")

