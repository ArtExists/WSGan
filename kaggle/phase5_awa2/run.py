"""Kaggle runner for Phase 5 (ZeroDiff + seen-relative warm start), one dataset.

MODE "timing": a few epochs of each stage, to measure time per epoch and check the pipeline end to end.
MODE "clean": per seed, train ZeroDiff DRG then DFG for the full 300 epochs with no test-based selection
(final checkpoints), then trunk_eval.py (T-noise vs warm start, paired, 3 draws).
MODE "official": ZeroDiff's own protocol at its own seed (test-based checkpoint and epoch selection), for
the reproduction row, then trunk_eval.py on its selected checkpoints.

Inputs: `wsgan-code` (repo snapshot) and `wsgan-zerodiff-<ds>` (the authors' ce_ce.mat / con_paco.mat, and
sent_splits.mat for CUB). ZeroDiff code: github.com/FouriYe/ZeroDiff_ICLR25 at commit f34750d, patched by
scripts/zerodiff/patch_zerodiff.py. xlsa17 v2.0 from the official MPI link, checksums verified.
"""

import glob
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
MODE = "pilot"
SEEDS = [0]
DRAWS = 3
TIMING_EPOCHS = 3
PILOT_EPOCHS = 30  # pre-registered in results/phase5_pilot_prereg.md
URL = "http://datasets.d2.mpi-inf.mpg.de/xian/xlsa17.zip"
ZD_REPO, ZD_COMMIT = "https://github.com/FouriYe/ZeroDiff_ICLR25.git", "f34750d"

WORK = Path("/kaggle/working/WSGan")
hits = sorted(Path("/kaggle/input").rglob("split_time.py"), key=lambda p: len(p.parts))
hits = [h for h in hits if h.parent.name == "src" and (h.parent.parent / "scripts").exists()]
assert hits, "code dataset not found under /kaggle/input"
SRC = hits[0].parent.parent
if not WORK.exists():
    shutil.copytree(SRC, WORK)
os.chdir(WORK)
sys.path.insert(0, str(WORK))
COMMIT = (WORK / "COMMIT").read_text().strip() if (WORK / "COMMIT").exists() else "nogit"
print("code commit:", COMMIT, flush=True)
RES = WORK / "results"
(RES / "zerodiff_logs").mkdir(parents=True, exist_ok=True)


def sh(cmd: str, log: str, cwd=None) -> None:
    print(f"\n$ {cmd}", flush=True)
    t0 = time.time()
    with open(RES / log, "a", encoding="utf-8") as f:
        f.write(f"\n$ {cmd}\n")
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=cwd,
                             env=env)
        for line in p.stdout:
            line = f"{time.time() - t0:7.0f}s | {line}"
            sys.stdout.write(line)
            f.write(line)
            f.flush()
        if p.wait() != 0:
            raise SystemExit(f"FAILED: {cmd}")
        f.write(f"[elapsed {time.time() - t0:.0f}s]\n")
    print(f"[elapsed {time.time() - t0:.0f}s]", flush=True)


def mem_monitor(path: Path, every: int = 20) -> None:
    # host RAM and GPU memory every `every` seconds, to locate out-of-memory kills
    t0 = time.time()
    while True:
        try:
            ram = subprocess.run("free -m | awk 'NR==2{print $3\"/\"$2\" MB\"}'", shell=True,
                                 capture_output=True, text=True).stdout.strip()
            gpu = subprocess.run("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader",
                                 shell=True, capture_output=True, text=True).stdout.strip()
            with open(path, "a") as fm:
                fm.write(f"{time.time() - t0:7.0f}s ram {ram} | gpu {gpu}\n")
        except Exception as e:  # never let monitoring kill the run
            with open(path, "a") as fm:
                fm.write(f"monitor error {e}\n")
        time.sleep(every)


import threading  # noqa: E402
threading.Thread(target=mem_monitor, args=(RES / f"mem_phase5_{DATASET.lower()}_{MODE}.txt",), daemon=True).start()

# xlsa17 v2.0 (res101.mat for labels, att_splits.mat)
ref = json.load(open(WORK / "trees" / "xlsa17_v2_checksums.json"))["files"]
data = WORK / "data" / "xlsa17"
if not all((data / k).exists() for k in ref if k.split("/")[0] == DATASET):
    zpath = Path("/kaggle/tmp_xlsa17.zip")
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
    if k.split("/")[0] == DATASET:
        assert hashlib.sha256((data / k).read_bytes()).hexdigest() == v["sha256"], f"checksum mismatch {k}"

# ZeroDiff data root: xlsa17 files + the authors' fine-tuned features
root = Path("/kaggle/working/zdata")
(root / DATASET).mkdir(parents=True, exist_ok=True)
for f in ("res101.mat", "att_splits.mat"):
    if not (root / DATASET / f).exists():
        os.symlink(data / DATASET / f, root / DATASET / f)
for f in ("ce_ce.mat", "con_paco.mat") + (("sent_splits.mat",) if DATASET == "CUB" else ()):
    found = [p for p in Path("/kaggle/input").rglob(f) if f"zerodiff-{DATASET.lower()}" in str(p).lower()]
    assert found, f"{DATASET}/{f} not found under /kaggle/input"
    if not (root / DATASET / f).exists():
        os.symlink(found[0], root / DATASET / f)
print("zerodiff data:", sorted(p.name for p in (root / DATASET).iterdir()), flush=True)

# ZeroDiff code at a fixed commit, patched
zd = Path("/kaggle/working/zd")
if not zd.exists():
    subprocess.check_call(f"git clone -q {ZD_REPO} {zd} && cd {zd} && git checkout -q {ZD_COMMIT}", shell=True)
    subprocess.check_call(f"{sys.executable} {WORK}/scripts/zerodiff/patch_zerodiff.py {zd}", shell=True)
for sub in ("out", "log"):
    (zd / sub / DATASET).mkdir(parents=True, exist_ok=True)

from scripts.zerodiff.zd_args import DFG, DRG, EVAL_INTERVAL, OFFICIAL_SEED  # noqa: E402

py, d = sys.executable, DATASET.lower()
seeds = [OFFICIAL_SEED[DATASET]] if MODE == "official" else SEEDS
for seed in seeds:
    for f in glob.glob(str(zd / "out" / DATASET / "*")):
        os.remove(f)
    log = f"log_phase5_{d}_{MODE}.txt"
    extra = {"timing": f" --nepoch {TIMING_EPOCHS}", "pilot": f" --nepoch {PILOT_EPOCHS}"}.get(MODE, "")
    ev_drg = EVAL_INTERVAL["DRG"] if MODE in ("official", "timing") else 100000
    ev_dfg = EVAL_INTERVAL["DFG"] if MODE in ("official",) else (1 if MODE == "timing" else 100000)
    sh(f"{py} zerodiff_DRG_train.py {DRG[DATASET]} --dataroot {root} --manualSeed {seed} "
       f"--eval_interval {ev_drg}{extra}", log, cwd=zd)
    pick = "_gzsl.tar" if MODE == "official" else "_final.tar"
    netR = [p for p in glob.glob(str(zd / "out" / DATASET / "zerodiff_DRG_*")) if p.endswith(pick)]
    assert len(netR) == 1, netR
    sh(f"{py} zerodiff_DFG_train.py {DFG[DATASET]} --dataroot {root} --manualSeed {seed} "
       f"--eval_interval {ev_dfg} --netR_model_path '{netR[0]}'{extra}", log, cwd=zd)
    dfgs = sorted(p for p in glob.glob(str(zd / "out" / DATASET / "zerodiff_DFG_*")))
    print("DFG checkpoints:", [Path(p).name for p in dfgs], flush=True)
    pick_g = "gzsl_V.tar" if MODE == "official" else "_final.tar"
    netG = [p for p in dfgs if p.endswith(pick_g)]
    assert len(netG) == 1, netG
    sh(f"{py} {WORK}/scripts/zerodiff/trunk_eval.py --dataset {DATASET} --dataroot {root} --drg '{netR[0]}' "
       f"--dfg '{netG[0]}' --seed {seed} --tag {MODE} --draws {DRAWS} "
       f"--out {RES}/zerodiff_{d}_{MODE}_seed{seed}.json", log, cwd=zd)
    for f in glob.glob(str(zd / "log" / DATASET / "*")):
        shutil.copy2(f, RES / "zerodiff_logs" / f"seed{seed}_{Path(f).name.replace(':', '-')}")

shutil.rmtree(data, ignore_errors=True)
print("\nDONE", flush=True)
