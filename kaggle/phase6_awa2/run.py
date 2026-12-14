"""Kaggle runner for Phase 6 (results/phase6_strong_features_plan.md): our generator on ZeroDiff's fine-tuned
features (ce_ce.mat), every setting frozen from the res101 validation runs. One dataset, 5 seeds.

Inputs:  `wsgan-code` (repo snapshot with COMMIT) and `wsgan-zerodiff-<ds>` (the authors' ce_ce.mat).
Data:    xlsa17 v2.0 from the official MPI link, checked against trees/xlsa17_v2_checksums.json.
Steps:   E-cls split times on the fine-tuned seen trainval features -> per seed: train (frozen epochs), Table 1
         methods, Table 2 methods (T-real-sim, alpha-mix with the Phase 4 alpha) and H4 diagnostics ->
         summaries. Configs: configs/<ds>_test_ft.yaml, configs/<ds>_test_phase3_ft.yaml.
"""

import hashlib
import time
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
    t0 = time.time()
    with open(WORK / "results" / log, "a", encoding="utf-8") as f:
        f.write(f"\n$ {cmd}\n")
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in p.stdout:
            sys.stdout.write(line)
            f.write(line)
            f.flush()
        if p.wait() != 0:
            raise SystemExit(f"FAILED: {cmd}")
        f.write(f"[elapsed {time.time() - t0:.0f}s]\n")
    print(f"[elapsed {time.time() - t0:.0f}s]", flush=True)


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

# ---- fine-tuned features (ZeroDiff's ce_ce.mat), checked against the local file ---------------
CE_SHA = {"CUB": "3a8ab2e7ce8978479c7679a4bd0eaa5ed15c2a0534aaa9773eb8495e2abc962e",
          "AWA2": "17f88b00d0a6635402dd1184bb2ac9a3a071dd75c1338f39421af752b50a9309"}
found = [p for p in Path("/kaggle/input").rglob("ce_ce.mat") if f"zerodiff-{DATASET.lower()}" in str(p).lower()]
assert found, "ce_ce.mat not found under /kaggle/input"
ce = WORK / "data" / "zerodiff" / DATASET / "ce_ce.mat"
ce.parent.mkdir(parents=True, exist_ok=True)
if not ce.exists():
    os.symlink(found[0], ce)
assert hashlib.sha256(ce.read_bytes()).hexdigest() == CE_SHA[DATASET], "ce_ce.mat checksum mismatch"
print("checksum OK", ce, flush=True)

# ---- pipeline -----------------------------------------------------------------------------
py = sys.executable
d = DATASET.lower()
cfg_tr, cfg_te = f"configs/{d}_test_ft.yaml", f"configs/{d}_test_phase3_ft.yaml"
log = f"log_phase6_{d}.txt"
if not (WORK / "results" / f"split_times_{d}_ft_test_seed0.json").exists():
    sh(f"{py} scripts/split_times.py --config {cfg_te} --seed 0 --skip-ecom", log)
for k in SEEDS:
    if not (WORK / "data" / "checkpoints" / f"{d}_ft_test_seed{k}.pt").exists():
        sh(f"{py} scripts/train.py --config {cfg_tr} --seed {k}", log)
    sh(f"{py} scripts/test_phase3.py --config {cfg_te} --seed {k}", log)
    sh(f"{py} scripts/phase4_gpu.py --config {cfg_te} --seed {k}", log)
sh(f"{py} scripts/test_phase3.py --config {cfg_te} --summary", log)
sh(f"{py} scripts/phase4_gpu.py --config {cfg_te} --summary", log)

shutil.rmtree(WORK / "data" / "xlsa17", ignore_errors=True)
(WORK / "data" / "zerodiff" / DATASET / "ce_ce.mat").unlink(missing_ok=True)
print("\nDONE", flush=True)
