"""Kaggle runner for Phase 3 (validation only): train denoiser -> split times -> handover sweep.

Inputs:  the private Kaggle dataset `wsgan-code` (a snapshot of this repo, with COMMIT file).
Data:    xlsa17 v2.0 is downloaded from the official MPI link and checked against
         trees/xlsa17_v2_checksums.json (needs Internet ON for the kernel).
Outputs: /kaggle/working/WSGan/results (results.csv rows, JSON, figures, logs) and
         data/checkpoints. Download them with `kaggle kernels output`.

WSGAN_DATASETS (default "AWA2" for run v6; CUB,AWA2 for both) selects what runs.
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

# run v6: AWA2-only rerun with N up to 3000
DATASETS = os.environ.get("WSGAN_DATASETS", "AWA2").split(",")
SEED = 0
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
if not all((data / k).exists() for k in ref if k.split("/")[0] in DATASETS):
    zpath = Path("/kaggle/tmp_xlsa17.zip")
    print(f"downloading {URL}", flush=True)
    urllib.request.urlretrieve(URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            parts = name.split("/")
            if len(parts) == 4 and parts[2] in DATASETS and parts[3]:
                (data / parts[2]).mkdir(parents=True, exist_ok=True)
                with z.open(name) as src, open(data / parts[2] / parts[3], "wb") as dst:
                    shutil.copyfileobj(src, dst)
    zpath.unlink()
for k, v in ref.items():
    if k.split("/")[0] not in DATASETS:
        continue
    h = hashlib.sha256((data / k).read_bytes()).hexdigest()
    assert h == v["sha256"], f"checksum mismatch for {k}"
    print(f"checksum OK {k}", flush=True)

# ---- pipeline per dataset -----------------------------------------------------------------
py = sys.executable
for ds in DATASETS:
    d = ds.lower()
    ckpt = WORK / "data" / "checkpoints" / f"{d}_val_seed{SEED}.pt"
    if not ckpt.exists():
        sh(f"{py} scripts/train.py --config configs/{d}_val.yaml", f"log_train_{d}_val.txt")
    st = WORK / "results" / f"split_times_{d}_val_seed{SEED}.json"
    if not st.exists():
        sh(f"{py} scripts/split_times.py --config configs/{d}_val_phase3.yaml --seed {SEED}",
           f"log_split_times_{d}_val.txt")
    sh(f"{py} scripts/sweep_handover.py --config configs/{d}_val_phase3.yaml --seed {SEED}",
       f"log_sweep_{d}_val.txt")

# keep outputs small: drop raw features, keep checkpoints + results
shutil.rmtree(WORK / "data" / "xlsa17", ignore_errors=True)
print("\nDONE", flush=True)
