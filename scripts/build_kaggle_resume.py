"""Generate a private Kaggle continuation notebook from the complete pipeline."""

import json
from pathlib import Path

from scripts.build_notebook import build

TARGET = Path(__file__).resolve().parents[1] / "notebooks/kaggle_resume.ipynb"

# Replace platform setup and training only. Keep the embedded pipeline in sync.
CELLS = {
    0: r'''# Pixels to Prognosis · Resume the Colab run on Kaggle

**Private training notebook · One visible T4 · Epochs 13 through 20**

1. Attach the official Pixels to Prognosis competition input and one **private** dataset with five files at its root. Use only your team's trusted files from the stopped Colab session.
2. From the experiment folder take `last.pt`, `best_model.pt`, `epochs.csv` and `sessions.csv`. Add `training_progress.csv` from the parent folder. Keep the header-only session log if shutdown interrupted the last write. Exclude scans, identifiers, split files, tokens and all other files.
3. Enable the T4 accelerator and package installation. The trainer uses only device 0. Check the original session is stopped and the time bound below applies. Run once, without any parallel version or other trainer.

This notebook reconstructs the original split from the official files. It refuses to start from random weights. It stops after three validations without improvement, at epoch 20 or at the cumulative time limit, whichever comes first. Download **private_resume** from Output before closing the session. Keep this notebook and its inputs private. Use the separate full pipeline for submission.''',
    1: r'''import os, sys, subprocess
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/temp/pixels")
OUT = WORK / "private"
SAVE = Path("/kaggle/working/private_resume")
# Observed disconnected by this UTC time. This is an upper bound for the original run only.
STOPPED_BY = "2026-12-15T06:44:29Z"
locations = [INPUT / "competitions/pixels-to-prognosis", INPUT / "pixels-to-prognosis"]
DATA = next((p for p in locations if p.is_dir()), None)
if DATA is None:
    raise FileNotFoundError("Attach the official Pixels to Prognosis input on Kaggle.")
required = ("last.pt", "best_model.pt", "epochs.csv", "sessions.csv", "training_progress.csv")
roots = [*INPUT.glob("datasets/*/*"), *INPUT.glob("*")]
sources = {p for p in roots if p.is_dir() and all((p / f).is_file() for f in required)}
if len(sources) != 1:
    raise RuntimeError("Attach exactly one private dataset with all five restart files at its root.")
SOURCE = sources.pop()
if SAVE.exists() or (OUT / "dynunet_regions_fold0").exists():
    raise RuntimeError("Existing run detected. Preserve the output and check usage before continuing.")
WORK.mkdir(parents=True, exist_ok=True)
os.chdir(WORK)
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))
for folder in ("configs", "src/data", "src/losses", "src/metrics", "src/models", "src/utils"):
    Path(folder).mkdir(parents=True, exist_ok=True)
print("Both inputs found. Training has not started.")''',
    3: r'''subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
# Check in a fresh process with the same environment as the trainer.
probe = """import torch
if torch.cuda.device_count() != 1 or 'T4' not in torch.cuda.get_device_name(0).split():
    raise RuntimeError('Select a T4 in Kaggle accelerator settings')
print(torch.__version__, torch.cuda.get_device_name(0))
"""
subprocess.run([sys.executable, "-c", probe], check=True)''',
    4: r'''## Check both checkpoints before rebuilding the split

The original weights, optimizer and schedule must be present. These checks only read the five private input files.''',
    5: r'''import csv, torch, math, hashlib
CONFIG = "configs/dynunet_regions.yaml"
EXP = OUT / "dynunet_regions_fold0"

def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))

def check_source():
    latest = torch.load(SOURCE / "last.pt", map_location="cpu", weights_only=True)
    best = torch.load(SOURCE / "best_model.pt", map_location="cpu", weights_only=True)
    if latest["epoch"] != 12 or best["epoch"] != 12 or latest["best_rank"] != best["best_rank"]:
        raise ValueError("Expected the original epoch 12 checkpoint and its epoch 12 best weights.")
    if not all(latest.get(k) for k in ("model_state", "optimizer_state", "scheduler_state", "split_hash")):
        raise ValueError("Missing optimizer, scheduler, split hash or weights.")
    if latest["config"] != best["config"] or not best["model_state"]:
        raise ValueError("Inconsistent model state or configuration.")
    log = SOURCE / "epochs.csv"
    if hashlib.sha256(log.read_bytes()).hexdigest() != "15054cbf8d8ffd70f88766bc87a8da525239800d41aa4d3101d966dc2692289b":
        raise ValueError("The epoch log does not match the original Colab run.")
    history = read_csv(log)
    if [int(r["epoch"]) for r in history] != list(range(1, 13)):
        raise ValueError("Expected exactly 12 completed epochs.")
    if len({r["session_id"] for r in history}) != 1 or not all("T4" in r["gpu_name"].split() for r in history):
        raise ValueError("This notebook requires the original single T4 session.")
    score = float(history[-1]["val_score_85"])
    if not math.isclose(score, best["best_rank"][0], abs_tol=1e-5):
        raise ValueError("The epoch 12 score does not match the observed Colab run.")
    print("Verified epoch 12 against the original log.")
    return latest["split_hash"], latest["config"], float(latest["cumulative_gpu_hours"])

SPLIT_HASH, ORIGINAL_CONFIG, CKPT_HOURS = check_source()
OUT.mkdir(parents=True, exist_ok=True)''',
    34: r'''## Verify the split, reconcile the interrupted session and resume

Training starts only after all checks pass. The original Colab logs stay untouched. If Colab did not record a shutdown, the time charged includes unfinished work up to the observed shutdown bound. The resulting CSV labels this estimate. Do not rerun from the same input after any additional GPU training.''',
    35: r'''import hashlib, shutil, yaml
from src.recover import recover, utc
from src.utils.budget import TrainingBudget

if hashlib.sha256((OUT / "splits.csv").read_bytes()).hexdigest() != SPLIT_HASH:
    raise ValueError("Generated split differs from Colab. Training blocked.")
if yaml.safe_load(Path(CONFIG).read_text()) != ORIGINAL_CONFIG:
    raise ValueError("Training configuration changed.")
if SAVE.exists() or EXP.is_symlink() or any(EXP.iterdir()) or (OUT / ".training-active").exists():
    raise RuntimeError("Found an existing run. Do not start another trainer.")
progress = read_csv(SOURCE / "training_progress.csv")
if not progress or any(float(r["prior_gpu_hours"]) != 0 for r in progress):
    raise ValueError("Expected progress for one original session starting at zero.")
start = utc(progress[0]["timestamp_utc"])
stop = utc(STOPPED_BY)
last_record = utc(progress[-1]["timestamp_utc"])
if not (start <= last_record <= stop and 3 <= (stop - start).total_seconds()/3600 <= 3.5):
    raise ValueError("The timestamps do not match the observed Colab session. Check the UTC log.")
if not (0 < CKPT_HOURS <= (stop - start).total_seconds()/3600 + 0.001):
    raise ValueError("Invalid checkpoint timing.")

# Redirect only model artifacts and timers into the persistent private output.
# Scans, regenerated split records and process logs stay outside notebook output.
SAVE.mkdir(exist_ok=False)
for name in required:
    shutil.copyfile(SOURCE / name, SAVE / name)
# Keep checkpoint writes atomic by pointing the whole experiment directory at SAVE.
# inspect-only created an empty folder, so only that empty directory can be removed.
EXP.rmdir()
EXP.symlink_to(SAVE, target_is_directory=True)
(OUT / "training_progress.csv").symlink_to(SAVE / "training_progress.csv")
shutil.copyfile(OUT / "preprocessing.csv", SAVE / "preprocessing.csv")
sessions = read_csv(EXP / "sessions.csv")
if not sessions:
    (OUT / ".training-active").write_text("Prior GPU hours 0.0")
    recovered = recover(EXP, STOPPED_BY, confirmed_stopped=True)
    print("Interrupted session charged through", recovered["end_utc"], "as an upper bound.")
else:
    row = sessions[0]
    history = read_csv(EXP / "epochs.csv")
    if (len(sessions) != 1 or row["session_id"] != history[-1]["session_id"]
            or row["gpu_name"] != history[-1]["gpu_name"] or int(row["end_epoch"]) != 12
            or not last_record <= utc(row["end_utc"]) <= stop
            or not math.isclose(float(row["duration_sec"]), float(row["cumulative_gpu_hours"]) * 3600, abs_tol=1)
            or not math.isclose(float(row["duration_sec"]), (utc(row["end_utc"]) - start).total_seconds(), abs_tol=3)
            or float(row["cumulative_gpu_hours"]) < CKPT_HOURS):
        raise ValueError("Check the session times before resuming.")
budget = TrainingBudget(OUT, ORIGINAL_CONFIG["training"]["max_gpu_hours"], "Tesla T4")
charged = float(recovered["cumulative_gpu_hours"] if not sessions else row["cumulative_gpu_hours"])
if not CKPT_HOURS <= charged <= budget.prior < budget.cap:
    raise RuntimeError("Prior GPU time does not permit a restart.")
print(f"Prior T4 usage charged {budget.prior:.4f} h. Cumulative cutoff {budget.cap} h.")
run("train", *training_args, "--resume", "--expect-epoch", 12, "--stop-at", 20, "--patience", 3)
print("Last completed epoch", read_csv(EXP / "epochs.csv")[-1]["epoch"])
print("Save the private_resume folder before ending this session.")''',
}


def build_resume():
    notebook = build()
    cells = notebook["cells"]
    if not cells[35]["source"][0].startswith("prior = ") or not cells[33]["source"][0].startswith("def run("):
        raise ValueError("Update Kaggle cell positions for the new pipeline layout")
    notebook["cells"] = cells[:36]
    notebook["metadata"].pop("colab", None)
    for index, source in CELLS.items():
        cells[index]["source"] = (source + "\n").splitlines(keepends=True)
    return notebook


if __name__ == "__main__":
    TARGET.write_text(json.dumps(build_resume(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
