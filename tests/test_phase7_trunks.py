"""Phase 7 control trunks: T-rand-out, T-noise-th and the fixed handover (CPU, tiny synthetic tree)."""

import unittest
from pathlib import Path

import torch

from phase7_fixture import REG_KW, REG_TRUNKS, build
from src.generate import synthesize_unseen_features

REF = Path(__file__).resolve().parent / "fixtures" / "phase7_regression_ref.pt"
KW = dict(n_per_class=40, t_scale=0.75, num_steps=10, guidance_scale=1.0, seed=3)


def run(trunk, **over):
    setup = build()
    kw = dict(KW)
    for k, v in over.items():
        (setup if k in setup else kw)[k] = v
    return setup, synthesize_unseen_features(**setup, trunk_type=trunk, **kw)


class TestPhase7Trunks(unittest.TestCase):
    def test_rand_out_never_draws_from_subtree(self) -> None:
        setup, (_, y, info) = run("T-rand-out")
        tree, seen, names = setup["tree"], set(setup["seen_class_names"]), setup["class_name_to_id"]
        for pc in info["per_class"]:
            sel = info["src_y"][y == pc["class"]]
            self.assertTrue(bool((sel >= 0).all()))
            if pc["ancestor"] == tree.root:
                continue
            inside = {names[n] for n in tree.seen_descendants(pc["ancestor"], seen)}
            drawn = set(sel.tolist())
            self.assertFalse(drawn & inside, f"class {pc['class']} drew from its own subtree")
            self.assertFalse(pc["fallback_root"])
            self.assertEqual(set(pc["source_counts"]), drawn)

    def test_rand_out_root_falls_back_to_t_real(self) -> None:
        # sp5 (id 5) has the root as deepest seen ancestor: no outside class exists.
        _, (x_ro, y_ro, info_ro) = run("T-rand-out", unseen_classes=[5])
        _, (x_tr, y_tr, info_tr) = run("T-real", unseen_classes=[5])
        self.assertTrue(info_ro["per_class"][0]["fallback_root"])
        self.assertTrue(torch.equal(x_ro, x_tr))
        self.assertTrue(torch.equal(info_ro["src_y"], info_tr["src_y"]))
        # in a full run only the root class is flagged
        _, (_, _, info) = run("T-rand-out")
        self.assertEqual([pc["class"] for pc in info["per_class"] if pc["fallback_root"]], [5])

    def test_noise_th_matches_t_real_schedule(self) -> None:
        _, (_, _, a) = run("T-real")
        _, (_, _, b) = run("T-noise-th")
        _, (_, _, c) = run("T-rand-out")
        for key in ("t_h", "t_start", "nfe"):
            self.assertEqual([p[key] for p in a["per_class"]], [p[key] for p in b["per_class"]], key)
            self.assertEqual([p[key] for p in a["per_class"]], [p[key] for p in c["per_class"]], key)
        self.assertTrue(all(p["t_start"] == p["t_h"] for p in b["per_class"]))
        self.assertTrue(bool((b["src_y"] == -1).all()))

    def test_t_override_same_handover_for_all_classes(self) -> None:
        _, (_, _, info) = run("T-real", t_override=950)
        self.assertEqual({p["t_h"] for p in info["per_class"]}, {950})
        self.assertEqual({p["t_start"] for p in info["per_class"]}, {950})
        self.assertGreater(len({p["t_a"] for p in info["per_class"]}), 1)  # classes differ in t_a

    def test_existing_trunks_bit_identical_to_pre_phase7_code(self) -> None:
        ref = torch.load(REF)
        for tr in REG_TRUNKS:
            x, y, info = synthesize_unseen_features(**build(), trunk_type=tr, **REG_KW)
            self.assertTrue(torch.equal(x, ref[tr]["x"]), tr)
            self.assertTrue(torch.equal(y, ref[tr]["y"]), tr)
            self.assertEqual(info["mean_nfe"], ref[tr]["mean_nfe"], tr)


if __name__ == "__main__":
    unittest.main()
