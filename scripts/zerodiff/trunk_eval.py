"""Phase 5: sample unseen features from a trained ZeroDiff with its own pure-noise start (T-noise) and with
our seen-relative warm start (T-real), then train ZeroDiff's own GZSL classifier (variant V: visual
features, one-step sampling) and evaluate. Training of ZeroDiff is not changed; only the start of sampling.

ZeroDiff has n_T = 4 steps. Default sampling: x_4 ~ N(0, I), x_0 = G(z, a, r, x_4, t=3).
Warm start at handover index k (1..4): x_k = sqrt(abar_k) x_rel + sqrt(1 - abar_k) eps, with x_rel a random
seen-descendant feature of u's deepest seen ancestor, then x_0 = G(z, a, r, x_k, t=k-1). z, r and the
classifier seed are shared between methods (paired).

Handover index predicted, not tuned: E-cls on ZeroDiff's own (preprocessed, seen trainval) features at its
4 noise levels. For each splitting node, k_pred = smallest k such that the "which child?" probe is at or
below chance + delta at every level >= k. Fixed k = 3 and k = 4 are reported as sensitivity rows.

Clean protocol: the classifier's final epoch (25 epochs, ZeroDiff's settings). The "best epoch" values
(ZeroDiff's own selection on test) are stored too, for the their-protocol row only.

Run from inside the patched ZeroDiff checkout:
  python <WSGan>/scripts/zerodiff/trunk_eval.py --dataset CUB --dataroot D --drg R.tar --dfg G.tar \
      --seed 0 --tag clean --out <WSGan>/results/zerodiff_cub_clean_seed0.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

WSGAN = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WSGAN))
sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(WSGAN / "scripts" / "zerodiff"))  # ZeroDiff also has a 'scripts' folder

import numpy as np
import scipy.io as sio
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

from zd_args import DFG
from src.tree import ClassTree

DELTA = 0.05
N_PROBE = 3000


def build(dataset: str, dataroot: str):
    sys.argv = ["zerodiff"] + DFG[dataset].split() + ["--dataroot", dataroot]
    from config_zerodiff import opt  # noqa: E402  (parses sys.argv)
    import datasets.image_util as util
    import zerodiff_tools
    import classifiers.classifier_images as classifier
    return opt, util, zerodiff_tools, classifier


def e_cls_levels(x, y, groups, sqrt_ab, gen):
    """Balanced probe accuracy for 'which child?' at each noise index k = 0..n_T."""
    idx = torch.cat([torch.nonzero(torch.isin(y, torch.tensor(g)), as_tuple=True)[0] for g in groups])
    lab = torch.zeros(len(y), dtype=torch.long)
    for j, g in enumerate(groups):
        lab[torch.isin(y, torch.tensor(g))] = j
    if len(idx) > N_PROBE:
        idx = idx[torch.randperm(len(idx), generator=gen)[:N_PROBE]]
    x0, l = x[idx], lab[idx].numpy()
    accs = []
    for k in range(len(sqrt_ab)):
        a = float(sqrt_ab[k])
        xt = a * x0 + (1 - a * a) ** 0.5 * torch.randn(x0.shape, generator=gen)
        clf = LogisticRegression(max_iter=300)
        accs.append(float(cross_val_score(clf, xt.numpy(), l, cv=5, scoring="balanced_accuracy").mean()))
    return accs, 1.0 / len(groups)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--drg", required=True)
    ap.add_argument("--dfg", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tag", default="clean")
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    opt, util, zt, classifier = build(a.dataset, a.dataroot)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    opt.cuda = dev == "cuda"
    torch.manual_seed(a.seed)
    data = util.DATA_LOADER(opt)
    nT = opt.n_T
    prior = zt.ddpmgan_prior_coefficients(opt.ddpmbeta1, opt.ddpmbeta2, nT, dev, False)
    sqrt_ab = prior.sqrt_alphas_bar.detach().cpu()
    sig_ab = prior.sigmas_bar.detach().cpu()

    netR = zt.DRG_Generator(opt).to(dev)
    sd = torch.load(a.drg, map_location=dev)
    netR.load_state_dict(sd["state_dict_G_con"] if "state_dict_G_con" in sd else sd["state_dict_R"])
    netG = zt.DFG_Generator(opt).to(dev)
    netG.load_state_dict(torch.load(a.dfg, map_location=dev)["state_dict_G"])
    netR.eval(), netG.eval()

    # class tree: ZeroDiff class index = res101 label - 1, names from the splits file
    names = [str(n[0][0]).strip() for n in sio.loadmat(f"{a.dataroot}/{a.dataset}/att_splits.mat")["allclasses_names"]]
    tree = ClassTree.from_json(str(WSGAN / "trees" / f"{a.dataset.lower()}.json"))
    seen = [int(c) for c in data.seenclasses]
    unseen = [int(c) for c in data.unseenclasses]
    seen_names = {names[c] for c in seen}
    name2id = {n: i for i, n in enumerate(names)}
    xs, ys = data.train_feature.float(), data.train_label.long()

    gen = torch.Generator().manual_seed(12345)
    info, split_cache = {}, {}
    for u in unseen:
        anc, _ = tree.deepest_seen_ancestor(names[u], seen_names)
        node = tree.nearest_splitting_ancestor(anc, seen_names)
        pool = [name2id[n] for n in tree.seen_descendants(anc, seen_names)]
        if node not in split_cache:
            kids = tree.seen_children(node, seen_names)
            groups = [[name2id[n] for n in tree.seen_descendants(kid, seen_names)] for kid in kids]
            accs, chance = e_cls_levels(xs, ys, groups, sqrt_ab, gen)
            ok = [acc <= chance + DELTA for acc in accs]
            k_pred = nT
            for k in range(nT, 0, -1):
                if all(ok[k:]):
                    k_pred = k
            split_cache[node] = {"probe_acc": accs, "chance": chance, "k_pred": k_pred, "n_children": len(groups)}
        info[u] = {"name": names[u], "ancestor": anc, "depth": tree.depth(anc), "split_node": node,
                   "pool_classes": pool, "k_pred": split_cache[node]["k_pred"]}
    print("split levels:", {n: (v["k_pred"], [round(x, 3) for x in v["probe_acc"]]) for n, v in split_cache.items()},
          flush=True)

    methods = {"T-noise": None, "T-real_kpred": "pred", "T-real_k4": 4, "T-real_k3": 3}
    out = {"dataset": a.dataset, "seed": a.seed, "tag": a.tag, "drg": Path(a.drg).name, "dfg": Path(a.dfg).name,
           "sqrt_alpha_bar": sqrt_ab.tolist(), "split_levels": split_cache,
           "unseen": {str(u): {k: v for k, v in info[u].items() if k != "pool_classes"} for u in unseen},
           "draws": []}
    num = int(os.environ.get("ZD_SMOKE_NUM", opt.syn_num))  # smoke tests only
    cls_epochs = int(os.environ.get("ZD_SMOKE_CLS_EPOCHS", 25))
    for r in range(a.draws):
        draw = {"draw": r, "methods": {}}
        for m, kspec in methods.items():
            t0 = time.time()
            g = torch.Generator(device="cpu").manual_seed(1000 * a.seed + 100 + r)  # same noise for every method
            feats, labs = [], []
            with torch.no_grad():
                for u in unseen:
                    att = data.attribute[u].to(dev).repeat(num, 1)
                    z = torch.randn(num, opt.noiseSize, generator=g).to(dev)
                    z_con = torch.randn(num, opt.noiseSize, generator=g).to(dev)
                    r_tp1 = torch.randn(num, 2048, generator=g).to(dev)
                    eps = torch.randn(num, opt.resSize, generator=g).to(dev)
                    pick = torch.randint(0, 1 << 30, (num,), generator=g)
                    r0 = netR(z_con, att, r_tp1, torch.full((num,), nT - 1, dtype=torch.int64, device=dev))
                    if kspec is None:
                        k, x_k = nT, eps
                    else:
                        k = info[u]["k_pred"] if kspec == "pred" else kspec
                        pool_idx = torch.nonzero(torch.isin(ys, torch.tensor(info[u]["pool_classes"])), as_tuple=True)[0]
                        x_rel = xs[pool_idx[pick % len(pool_idx)]].to(dev)
                        x_k = float(sqrt_ab[k]) * x_rel + float(sig_ab[k]) * eps
                    x0 = netG(z, att, r0, x_k, torch.full((num,), k - 1, dtype=torch.int64, device=dev))
                    feats.append(x0.cpu())
                    labs.append(torch.full((num,), u, dtype=torch.long))
            syn_x, syn_y = torch.cat(feats), torch.cat(labs)
            train_X = torch.cat((data.train_feature, syn_x), 0)
            train_Y = torch.cat((data.train_label, syn_y), 0)
            torch.manual_seed(a.seed * 10 + r)  # classifier init and batches: same for every method
            res = FinalAndBest(classifier, util, train_X, train_Y, data, opt.nclass_all, opt.cuda,
                               opt.classifier_lr, 0.5, cls_epochs, num)
            draw["methods"][m] = res.summary(unseen, seen)
            s = draw["methods"][m]
            print(f"seed={a.seed} draw={r} {m:14s} final U={s['final']['U']:.2f} S={s['final']['S']:.2f} "
                  f"H={s['final']['H']:.2f} | best-epoch H={s['best']['H']:.2f} [{time.time() - t0:.0f}s]", flush=True)
            del res, syn_x, syn_y, train_X, train_Y, feats, labs
            free_memory()
        out["draws"].append(draw)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
    print(f"Saved {a.out}", flush=True)


def free_memory() -> None:
    """Release memory between classifiers: ZeroDiff's own evaluation grows host RAM until the run is killed."""
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:  # glibc keeps freed large blocks; hand them back to the OS
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


class FinalAndBest:
    """ZeroDiff's CLASSIFIER (same model, optimiser, batches, 25 epochs), recording the final epoch as well as
    the best-H epoch that the original code reports."""

    def __init__(self, classifier, util, X, Y, data, nclass, cuda, lr, beta1, nepoch, bs):
        base = classifier.CLASSIFIER.__new__(classifier.CLASSIFIER)
        self.base = base
        fit_orig = classifier.CLASSIFIER.fit
        hist = []

        def fit(selfc):
            for epoch in range(selfc.nepoch):
                for i in range(0, selfc.ntrain, selfc.batch_size):
                    selfc.model.zero_grad()
                    bx, by = selfc.next_batch(selfc.batch_size)
                    selfc.input.copy_(bx)
                    selfc.label.copy_(by)
                    loss = selfc.criterion(selfc.model(selfc.input), selfc.label)
                    loss.backward()
                    selfc.optimizer.step()
                sl, s = selfc.val_gzsl(selfc.test_seen_feature, selfc.test_seen_label, selfc.seenclasses)
                ul, u = selfc.val_gzsl(selfc.test_unseen_feature, selfc.test_unseen_label, selfc.unseenclasses)
                h = float(2 * s * u / (s + u)) if (s + u) > 0 else 0.0
                hist.append({"S": float(s), "U": float(u), "H": h, "S_list": sl.tolist(), "U_list": ul.tolist()})
            b = max(hist, key=lambda e: e["H"])
            return b["S"], b["U"], b["H"], selfc.nepoch, b["U_list"], b["S_list"]

        classifier.CLASSIFIER.fit = fit
        try:
            classifier.CLASSIFIER.__init__(base, X, Y, data, nclass, cuda, lr, beta1, nepoch, bs, cls_mode="GZSL")
        finally:
            classifier.CLASSIFIER.fit = fit_orig
        self.hist = hist

    def summary(self, unseen, seen):
        f, b = self.hist[-1], max(self.hist, key=lambda e: e["H"])
        pct = lambda e: {"U": 100 * e["U"], "S": 100 * e["S"], "H": 100 * e["H"]}
        return {"final": pct(f), "best": pct(b),
                "per_unseen_final": dict(zip(map(str, unseen), f["U_list"])),
                "per_seen_final": dict(zip(map(str, seen), f["S_list"]))}


if __name__ == "__main__":
    main()
