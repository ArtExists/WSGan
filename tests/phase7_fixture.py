"""Tiny synthetic setup shared by the Phase 7 trunk tests (CPU, deterministic).

Tree: root -> fam0 {sp0, sp1 seen; sp2 unseen}, fam1 {sp3, sp6 seen; sp4 unseen}, fam2 {sp5 unseen}.
The deepest seen ancestor of sp5 is the root, which exercises the T-rand-out root fallback.
"""

import torch

from src.diffusion import CosineSchedule
from src.tree import ClassTree

NAMES = ["sp0", "sp1", "sp2", "sp3", "sp4", "sp5", "sp6"]
SEEN = ["sp0", "sp1", "sp3", "sp6"]
UNSEEN = [2, 4, 5]
SPLIT_TIMES = {"fam0": 600, "fam1": 700, "root": 900}
DIM, ATTR_DIM, PER_CLASS = 8, 6, 30


def build():
    nodes = {"root": {"parent": None, "depth": 0}}
    for fam, kids in (("fam0", ["sp0", "sp1", "sp2"]), ("fam1", ["sp3", "sp4", "sp6"]), ("fam2", ["sp5"])):
        nodes[fam] = {"parent": "root", "depth": 1}
        for k in kids:
            nodes[k] = {"parent": fam, "depth": 2}
    tree = ClassTree(nodes)
    id_to_name = dict(enumerate(NAMES))
    name_to_id = {n: i for i, n in id_to_name.items()}

    g = torch.Generator().manual_seed(1234)
    seen_ids = [name_to_id[n] for n in SEEN]
    x_seen = torch.cat([torch.randn(PER_CLASS, DIM, generator=g) + 3.0 * i for i in seen_ids])
    y_seen = torch.tensor([i for i in seen_ids for _ in range(PER_CLASS)], dtype=torch.long)
    attrs = torch.randn(len(NAMES), ATTR_DIM, generator=g)
    W = torch.randn(DIM, DIM, generator=g) * 0.1
    V = torch.randn(ATTR_DIM, DIM, generator=g) * 0.1

    def eps_fn(z, t, c=None):
        tt = t.float().view(-1, 1) / 1000.0 if torch.is_tensor(t) else float(t) / 1000.0
        out = torch.tanh(z @ W + tt)
        return out if c is None else out + torch.tanh(c @ V)

    return dict(
        unseen_classes=UNSEEN, class_id_to_name=id_to_name, class_name_to_id=name_to_id,
        seen_class_names=SEEN, tree=tree, split_times=dict(SPLIT_TIMES), x_seen=x_seen, y_seen=y_seen,
        class_attrs=attrs, eps_fn=eps_fn, schedule=CosineSchedule(T=1000),
    )


REG_TRUNKS = ["T-noise", "T-real", "T-real-sim", "T-gauss"]
REG_KW = dict(n_per_class=5, t_scale=0.75, num_steps=10, guidance_scale=1.0, seed=7)
