"""Reconcile an interrupted T4 run after verifying that the original VM has stopped."""

import argparse
import csv
import datetime as dt
import hashlib
import math
import re
from pathlib import Path

import torch


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def utc(value):
    stamp = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Include a UTC offset in timestamps")
    return stamp.astimezone(dt.timezone.utc)


def recover(run: Path, stopped_by: str, *, confirmed_stopped=False):
    """Preview by default. Only reconcile a single identifiable interrupted session."""
    root = run.parent
    marker = root / ".training-active"
    prior = float(marker.read_text().removeprefix("Prior GPU hours "))
    stop = utc(stopped_by)
    if not math.isfinite(prior) or prior < 0 or stop > dt.datetime.now(dt.timezone.utc):
        raise ValueError("Check prior usage and the observed shutdown time")
    progress = read_rows(root / "training_progress.csv")
    if not progress or float(progress[-1]["prior_gpu_hours"]) != prior:
        raise ValueError("No matching progress record")
    last = progress[-1]
    start = utc(last["timestamp_utc"]) - dt.timedelta(seconds=float(last["session_seconds"]))
    # Round upward to include the partial last second and timestamp precision.
    seconds = math.ceil((stop - start).total_seconds() + 0.001)
    total = prior + seconds / 3600
    if stop < utc(last["timestamp_utc"]) or total < float(last["cumulative_gpu_hours"]):
        raise ValueError("Shutdown precedes recorded training progress")
    epochs = read_rows(run / "epochs.csv")
    sessions = read_rows(run / "sessions.csv")
    for path in run.glob("recovered_*.csv"):
        sessions.extend(read_rows(path))
    known = {s["session_id"] for s in sessions}
    pending = [e for e in epochs if e["session_id"] not in known]
    if not pending or len({e["session_id"] for e in pending}) != 1 or epochs[-len(pending):] != pending:
        raise ValueError("Expected one unlogged final session with completed epochs")
    sid = pending[0]["session_id"]
    gpu = pending[0]["gpu_name"]
    if not re.fullmatch("[a-f0-9]{8}", sid) or "T4" not in gpu.split():
        raise ValueError("Invalid T4 session identity")
    if abs(sum(float(s["duration_sec"]) for s in sessions) - prior * 3600) > 1:
        raise ValueError("Reconcile earlier sessions first")
    if any(e["gpu_name"] != gpu or not start.replace(microsecond=0) <= utc(e["timestamp_utc"]) <= stop
           or not prior <= float(e["cumulative_gpu_hours"]) <= total for e in pending):
        raise ValueError("Epoch timing or GPU does not match the interrupted session")
    ckpt = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
    if (ckpt["split_hash"] != hashlib.sha256((root / "splits.csv").read_bytes()).hexdigest()
            or [int(e["epoch"]) for e in epochs] != list(range(1, ckpt["epoch"] + 1))
            or not prior <= ckpt["cumulative_gpu_hours"] <= total):
        raise ValueError("Checkpoint and recorded training history disagree")
    row = dict(session_id=sid, start_utc=start.isoformat(), end_utc=stop.isoformat(),
               duration_sec=seconds, duration_hours=seconds / 3600, cumulative_gpu_hours=total,
               gpu_name=gpu, seed=ckpt["seed"], config_path="config_resolved.yaml",
               start_epoch=int(pending[0]["epoch"]), end_epoch=ckpt["epoch"],
               selected_val_dice_mean=ckpt["best_dice"], timing="interrupted_upper_bound")
    if confirmed_stopped:
        target = run / f"recovered_{sid}.csv"
        with target.with_suffix(".tmp").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        # Kaggle's run folder can link to /kaggle/working on a different
        # filesystem from the marker in /kaggle/temp. Only rename within run.
        # Keep the active marker until both the archive and ledger are closed.
        with (run / f".interrupted-{sid}").open("xb") as archive:
            archive.write(marker.read_bytes())
        target.with_suffix(".tmp").rename(target)
        marker.unlink()
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--stopped-by", required=True, help="Verified upper bound in ISO UTC")
    parser.add_argument("--confirmed-stopped", action="store_true", help="Write after checking session status")
    args = parser.parse_args()
    print(recover(args.run, args.stopped_by, confirmed_stopped=args.confirmed_stopped))
