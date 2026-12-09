"""Build verified class trees for CUB (from Chen et al. ACM MM 2018 HSE) and AWA2."""

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tree import ClassTree

# Biological taxonomy for all 50 AwA2 classes: (order, family, genus)
# Standard mammalian taxonomy (Order -> Family -> Genus -> Species), keeping
# Cetacea separate from terrestrial Artiodactyla (10 orders total, matching HGAN's order count).
AWA2_TAXONOMY: Dict[str, Tuple[str, str, str]] = {
    "antelope": ("Artiodactyla", "Bovidae", "Antilope"),
    "buffalo": ("Artiodactyla", "Bovidae", "Bubalus"),
    "cow": ("Artiodactyla", "Bovidae", "Bos"),
    "ox": ("Artiodactyla", "Bovidae", "Bos"),
    "sheep": ("Artiodactyla", "Bovidae", "Ovis"),
    "deer": ("Artiodactyla", "Cervidae", "Cervus"),
    "moose": ("Artiodactyla", "Cervidae", "Alces"),
    "giraffe": ("Artiodactyla", "Giraffidae", "Giraffa"),
    "hippopotamus": ("Artiodactyla", "Hippopotamidae", "Hippopotamus"),
    "pig": ("Artiodactyla", "Suidae", "Sus"),
    "blue+whale": ("Cetacea", "Balaenopteridae", "Balaenoptera"),
    "humpback+whale": ("Cetacea", "Balaenopteridae", "Megaptera"),
    "dolphin": ("Cetacea", "Delphinidae", "Tursiops"),
    "killer+whale": ("Cetacea", "Delphinidae", "Orcinus"),
    "chihuahua": ("Carnivora", "Canidae", "Canis"),
    "collie": ("Carnivora", "Canidae", "Canis"),
    "dalmatian": ("Carnivora", "Canidae", "Canis"),
    "german+shepherd": ("Carnivora", "Canidae", "Canis"),
    "wolf": ("Carnivora", "Canidae", "Canis"),
    "fox": ("Carnivora", "Canidae", "Vulpes"),
    "persian+cat": ("Carnivora", "Felidae", "Felis"),
    "siamese+cat": ("Carnivora", "Felidae", "Felis"),
    "leopard": ("Carnivora", "Felidae", "Panthera"),
    "lion": ("Carnivora", "Felidae", "Panthera"),
    "tiger": ("Carnivora", "Felidae", "Panthera"),
    "bobcat": ("Carnivora", "Felidae", "Lynx"),
    "skunk": ("Carnivora", "Mephitidae", "Mephitis"),
    "otter": ("Carnivora", "Mustelidae", "Lutra"),
    "weasel": ("Carnivora", "Mustelidae", "Mustela"),
    "walrus": ("Carnivora", "Odobenidae", "Odobenus"),
    "seal": ("Carnivora", "Phocidae", "Phoca"),
    "raccoon": ("Carnivora", "Procyonidae", "Procyon"),
    "giant+panda": ("Carnivora", "Ursidae", "Ailuropoda"),
    "grizzly+bear": ("Carnivora", "Ursidae", "Ursus"),
    "polar+bear": ("Carnivora", "Ursidae", "Ursus"),
    "bat": ("Chiroptera", "Vespertilionidae", "Myotis"),
    "mole": ("Eulipotyphla", "Talpidae", "Talpa"),
    "rabbit": ("Lagomorpha", "Leporidae", "Oryctolagus"),
    "horse": ("Perissodactyla", "Equidae", "Equus"),
    "zebra": ("Perissodactyla", "Equidae", "Equus"),
    "rhinoceros": ("Perissodactyla", "Rhinocerotidae", "Rhinoceros"),
    "spider+monkey": ("Primates", "Atelidae", "Ateles"),
    "chimpanzee": ("Primates", "Hominidae", "Pan"),
    "gorilla": ("Primates", "Hominidae", "Gorilla"),
    "elephant": ("Proboscidea", "Elephantidae", "Elephas"),
    "beaver": ("Rodentia", "Castoridae", "Castor"),
    "hamster": ("Rodentia", "Cricetidae", "Mesocricetus"),
    "mouse": ("Rodentia", "Muridae", "Mus"),
    "rat": ("Rodentia", "Muridae", "Rattus"),
    "squirrel": ("Rodentia", "Sciuridae", "Sciurus"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_cub_tree(data_dir: Path, out_dir: Path) -> ClassTree:
    att = sio.loadmat(data_dir / "xlsa17" / "CUB" / "att_splits.mat")
    cub_names = [str(x[0][0]) for x in att["allclasses_names"]]

    hse_by_name: Dict[str, Tuple[int, int, int, int]] = {}
    for fn in ["train_images_4_level_V1.txt", "test_images_4_level_V1.txt"]:
        with open(data_dir / "hse_cub" / fn, "r", encoding="utf-8") as f:
            for line in f:
                img, c, g, fam, ord_ = line.strip().split()
                sp_dir = img.split("/")[0]
                tup = (int(c), int(g), int(fam), int(ord_))
                if sp_dir in hse_by_name:
                    assert hse_by_name[sp_dir] == tup
                hse_by_name[sp_dir] = tup

    assert len(cub_names) == 200
    for name in cub_names:
        assert name in hse_by_name, f"Missing CUB class in HSE hierarchy: {name}"

    nodes: Dict[str, dict] = {"root": {"parent": None, "depth": 0}}
    prov_rows = []
    for name in cub_names:
        c_id, g_id, f_id, o_id = hse_by_name[name]
        o_node = f"order_{o_id}"
        f_node = f"family_{f_id}"
        g_node = f"genus_{g_id}"
        nodes[o_node] = {"parent": "root", "depth": 1}
        nodes[f_node] = {"parent": o_node, "depth": 2}
        nodes[g_node] = {"parent": f_node, "depth": 3}
        nodes[name] = {"parent": g_node, "depth": 4}
        prov_rows.append({
            "species": name,
            "hse_species_id": c_id,
            "genus": g_node,
            "family": f_node,
            "order": o_node,
        })

    n_orders = sum(1 for v in nodes.values() if v["depth"] == 1)
    n_families = sum(1 for v in nodes.values() if v["depth"] == 2)
    n_genera = sum(1 for v in nodes.values() if v["depth"] == 3)
    n_species = sum(1 for v in nodes.values() if v["depth"] == 4)
    assert (n_orders, n_families, n_genera, n_species) == (13, 37, 122, 200)

    tree = ClassTree(nodes)
    tree.to_json(
        str(out_dir / "cub.json"),
        metadata={
            "source": "Chen et al., ACM MM 2018 (HCPLab-SYSU/HSE 4-level hierarchy)",
            "counts": {"orders": n_orders, "families": n_families, "genera": n_genera, "species": n_species},
        },
    )
    with open(out_dir / "cub_provenance.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["species", "hse_species_id", "genus", "family", "order"])
        w.writeheader()
        w.writerows(prov_rows)
    return tree


def build_awa2_tree(data_dir: Path, out_dir: Path) -> ClassTree:
    att = sio.loadmat(data_dir / "xlsa17" / "AWA2" / "att_splits.mat")
    awa_names = [str(x[0][0]) for x in att["allclasses_names"]]
    assert len(awa_names) == 50
    assert set(awa_names) == set(AWA2_TAXONOMY.keys())

    nodes: Dict[str, dict] = {"root": {"parent": None, "depth": 0}}
    prov_rows = []
    for name in awa_names:
        order, family, genus = AWA2_TAXONOMY[name]
        o_node = f"order_{order}"
        f_node = f"family_{family}"
        g_node = f"genus_{genus}"
        nodes[o_node] = {"parent": "root", "depth": 1}
        nodes[f_node] = {"parent": o_node, "depth": 2}
        nodes[g_node] = {"parent": f_node, "depth": 3}
        nodes[name] = {"parent": g_node, "depth": 4}
        prov_rows.append({"species": name, "genus": genus, "family": family, "order": order})

    n_orders = sum(1 for v in nodes.values() if v["depth"] == 1)
    n_families = sum(1 for v in nodes.values() if v["depth"] == 2)
    n_genera = sum(1 for v in nodes.values() if v["depth"] == 3)
    n_species = sum(1 for v in nodes.values() if v["depth"] == 4)
    assert (n_orders, n_species) == (10, 50)

    tree = ClassTree(nodes)
    tree.to_json(
        str(out_dir / "awa2.json"),
        metadata={
            "source": "Biological taxonomy (Order -> Family -> Genus -> Species), awaiting user review",
            "counts": {"orders": n_orders, "families": n_families, "genera": n_genera, "species": n_species},
        },
    )
    with open(out_dir / "awa2_provenance.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["species", "genus", "family", "order"])
        w.writeheader()
        w.writerows(prov_rows)
    return tree


def summarize_depth_distribution(ds: str, data_dir: Path, tree: ClassTree) -> None:
    res = sio.loadmat(data_dir / "xlsa17" / ds / "res101.mat")
    att = sio.loadmat(data_dir / "xlsa17" / ds / "att_splits.mat")
    labels = res["labels"].ravel() - 1
    names = [str(x[0][0]) for x in att["allclasses_names"]]

    for split_name, seen_key, unseen_key in [
        ("val", "train_loc", "val_loc"),
        ("test", "trainval_loc", "test_unseen_loc"),
    ]:
        s_idx = att[seen_key].ravel() - 1
        u_idx = att[unseen_key].ravel() - 1
        seen_names = {names[int(c)] for c in np.unique(labels[s_idx])}
        unseen_names = [names[int(c)] for c in np.unique(labels[u_idx])]
        depth_counts = {0: 0, 1: 0, 2: 0, 3: 0}
        for u in unseen_names:
            _, d = tree.deepest_seen_ancestor(u, seen_names)
            depth_counts[d] = depth_counts.get(d, 0) + 1
        print(f"  {ds} ({split_name}: {len(seen_names)} seen / {len(unseen_names)} unseen) deepest seen ancestor depths (3=genus,2=fam,1=order,0=root): {depth_counts}")


def main() -> None:
    data_dir = ROOT / "data"
    out_dir = ROOT / "trees"
    out_dir.mkdir(parents=True, exist_ok=True)

    cub_tree = build_cub_tree(data_dir, out_dir)
    awa2_tree = build_awa2_tree(data_dir, out_dir)

    print("CUB tree built:", json.loads((out_dir / "cub.json").read_text())["metadata"])
    print("AWA2 tree built:", json.loads((out_dir / "awa2.json").read_text())["metadata"])
    summarize_depth_distribution("CUB", data_dir, cub_tree)
    summarize_depth_distribution("AWA2", data_dir, awa2_tree)

    checksums = {}
    for ds in ["CUB", "AWA2", "SUN"]:
        for fn in ["res101.mat", "att_splits.mat"]:
            p = data_dir / "xlsa17" / ds / fn
            checksums[f"{ds}/{fn}"] = {"size": p.stat().st_size, "sha256": sha256_file(p)}
    with open(out_dir / "xlsa17_checksums.json", "w", encoding="utf-8") as f:
        json.dump(checksums, f, indent=2)
    print("Saved checksums to trees/xlsa17_checksums.json")


if __name__ == "__main__":
    main()

