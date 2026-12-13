"""Kaggle runner for the Phase 3 FINAL test run (H1 table): one dataset, 5 seeds.

Inputs:  the private Kaggle dataset `wsgan-code` (a snapshot of this repo, with COMMIT file).
Data:    xlsa17 v2.0 from the official MPI link, checked against trees/xlsa17_v2_checksums.json.
Steps:   E-cls split times once (model-free, seen trainval features) -> per seed: train the
         denoiser on trainval with the frozen epoch count, evaluate the frozen methods on
         test_unseen -> H1 summary (mean +- std, Wilcoxon, bootstrap CI).
All settings come from configs/<ds>_test*.yaml, chosen on validation classes.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

DATASET = "AWA2"
SEEDS = [0, 1, 2, 3, 4]
URL = "http://datasets.d2.mpi-inf.mpg.de/xian/xlsa17.zip"

WORK = Path("/kaggle/working/WSGan")
hits = sorted(Path("/kaggle/input").rglob("split_time.py"), key=lambda p: len(p.parts))
hits = [h for h in hits if h.parent.name == "src" and (h.parent.parent / "scripts").exists()]
assert hits, f"code dataset not found under /kaggle/input: {[str(p) for p in Path('/kaggle/input').rglob('*')][:30]}"
SRC = hits[0].parent.parent
print("code from:", SRC, flush=True)
if not WORK.exists():
    shutil.copytree(SRC, WORK)
os.chdir(WORK)
os.environ["WSGAN_COMMIT"] = (WORK / "COMMIT").read_text().strip() if (WORK / "COMMIT").exists() else "nogit"
print("code commit:", os.environ["WSGAN_COMMIT"], flush=True)


def sh(cmd: str, log: str) -> None:
    print(f"\n$ {cmd}", flush=True)
    with open(WORK / "results" / log, "a", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            sys.stdout.write(line)
            f.write(line)
        if p.wait() != 0:
            raise SystemExit(f"FAILED: {cmd}")


# ---- data ---------------------------------------------------------------------------------
ref = json.load(open(WORK / "trees" / "xlsa17_v2_checksums.json"))["files"]
data = WORK / "data" / "xlsa17"
if not all((data / k).exists() for k in ref if k.split("/")[0] == DATASET):
    zpath = Path("/kaggle/tmp_xlsa17.zip")
    print(f"downloading {URL}", flush=True)
    urllib.request.urlretrieve(URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            parts = name.split("/")
            if len(parts) == 4 and parts[2] == DATASET and parts[3]:
                (data / parts[2]).mkdir(parents=True, exist_ok=True)
                with z.open(name) as src, open(data / parts[2] / parts[3], "wb") as dst:
                    shutil.copyfileobj(src, dst)
    zpath.unlink()
for k, v in ref.items():
    if k.split("/")[0] != DATASET:
        continue
    h = hashlib.sha256((data / k).read_bytes()).hexdigest()
    assert h == v["sha256"], f"checksum mismatch for {k}"
    print(f"checksum OK {k}", flush=True)

# ---- pipeline -----------------------------------------------------------------------------
py = sys.executable
d = DATASET.lower()
if not (WORK / "results" / f"split_times_{d}_test_seed0.json").exists():
    sh(f"{py} scripts/split_times.py --config configs/{d}_test_phase3.yaml --seed 0 --skip-ecom",
       f"log_split_times_{d}_test.txt")
for k in SEEDS:
    if not (WORK / "data" / "checkpoints" / f"{d}_test_seed{k}.pt").exists():
        sh(f"{py} scripts/train.py --config configs/{d}_test.yaml --seed {k}", f"log_train_{d}_test.txt")
    sh(f"{py} scripts/test_phase3.py --config configs/{d}_test_phase3.yaml --seed {k}", f"log_test_{d}.txt")
    sh(f"{py} scripts/test_phase3.py --config configs/{d}_test_phase3.yaml --summary", f"log_test_{d}.txt")

shutil.rmtree(WORK / "data" / "xlsa17", ignore_errors=True)
print("\nDONE", flush=True)
