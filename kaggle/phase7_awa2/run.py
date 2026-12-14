"""Kaggle runner for Phase 7 (one dataset), pre-registration results/phase7_controls_prereg.md.

MODE = "val":  Step 3, choose the fixed handover t* for C3 on validation classes only
               (scripts/phase7_controls.py --fixed-t-val) -> results/phase7_fixed_t_<ds>_val.json
MODE = "test": Step 4, per test seed T-noise and T-real reruns, T-rand-out, T-noise-th, T-real-fixed(t*)
               plus T-rand-out diagnostics -> results/test7_<ds>_seed<k>.json, phase7_h4_<ds>_seed<k>.json

Inputs: the private datasets `wsgan-code` (repo snapshot with COMMIT) and `wsgan-ckpt-<ds>` (the Phase 3
checkpoints: 5 test seeds trained on trainval, and the validation checkpoint, selected weights only).
Data: xlsa17 v2.0 from the official MPI link, checked against trees/xlsa17_v2_checksums.json.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

DATASET = "AWA2"
MODE = "test"  # "val" (Step 3) or "test" (Step 4)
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

d = DATASET.lower()
ck_dir = WORK / "data" / "checkpoints"
ck_dir.mkdir(parents=True, exist_ok=True)
want = [f"{d}_test_seed{k}.pt" for k in SEEDS] + [f"{d}_val_seed0.pt"]
for name in want:
    found = sorted(Path("/kaggle/input").rglob(name))
    assert found, f"checkpoint {name} not found under /kaggle/input"
    if not (ck_dir / name).exists():
        shutil.copy2(found[0], ck_dir / name)
print("checkpoints:", ", ".join(want), flush=True)


T0 = time.time()


def sh(cmd: str, log: str) -> None:
    print(f"\n$ {cmd}", flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONPATH=f"{WORK};{WORK / 'scripts'};{WORK / 'tests'}".replace(";", ":"))
    with open(WORK / "results" / log, "a", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        for line in p.stdout:
            line = f"{time.time() - T0:7.0f}s | {line}"
            sys.stdout.write(line)
            sys.stdout.flush()
            f.write(line)
            f.flush()
        if p.wait() != 0:
            raise SystemExit(f"FAILED: {cmd}")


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
    assert hashlib.sha256((data / k).read_bytes()).hexdigest() == v["sha256"], f"checksum mismatch for {k}"
    print(f"checksum OK {k}", flush=True)

py = sys.executable
sh(f"{py} -m unittest discover -s tests -p 'test_phase7_trunks.py'", f"log_phase7_{d}_{MODE}.txt")
if MODE == "val":
    sh(f"{py} scripts/phase7_controls.py --config configs/{d}_test_phase3.yaml --fixed-t-val",
       f"log_phase7_{d}_{MODE}.txt")
else:
    cfg = f"configs/{d}_test_phase7.yaml"
    for k in SEEDS:
        sh(f"{py} scripts/phase7_controls.py --config {cfg} --seed {k}", f"log_phase7_{d}_{MODE}.txt")

shutil.rmtree(data, ignore_errors=True)
shutil.rmtree(ck_dir, ignore_errors=True)  # inputs, already stored as a Kaggle dataset
print("\nDONE", flush=True)
