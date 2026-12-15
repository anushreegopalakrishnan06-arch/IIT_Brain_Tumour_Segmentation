"""Reproduce the Kaggle temp/output boundary without a GPU or mounted data."""

import errno
import hashlib
from pathlib import Path

import pytest

from src import recover
from src.utils.budget import TrainingBudget


def test_recovery_across_mounts(tmp_path, monkeypatch):
    root = tmp_path / "temp"
    output = tmp_path / "working"
    root.mkdir()
    output.mkdir()
    run = root / "fold"
    run.symlink_to(output, target_is_directory=True)
    marker = root / ".training-active"
    marker.write_text("Prior GPU hours 0.0")
    (root / "splits.csv").write_bytes(b"split")
    (root / "training_progress.csv").write_text(
        "timestamp_utc,session_seconds,prior_gpu_hours,cumulative_gpu_hours\n"
        "2024-01-01T01:00:00Z,3600,0,1.0\n"
    )
    (run / "sessions.csv").write_text("session_id,duration_sec,cumulative_gpu_hours,gpu_name\n")
    (run / "epochs.csv").write_text(
        "epoch,session_id,timestamp_utc,gpu_name,cumulative_gpu_hours\n"
        "1,deadbeef,2024-01-01T00:30:00Z,Tesla T4,0.5\n"
    )
    checkpoint = dict(epoch=1, seed=42, best_dice=0.7, cumulative_gpu_hours=0.5,
                      split_hash=hashlib.sha256(b"split").hexdigest())
    monkeypatch.setattr(recover.torch, "load", lambda *a, **kw: checkpoint)
    rename = Path.rename

    def local_rename(src, dest):
        if src.parent.resolve() != dest.parent.resolve():
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return rename(src, dest)

    monkeypatch.setattr(Path, "rename", local_rename)
    stop = "2024-01-01T01:00:20Z"
    preview = recover.recover(run, stop)
    assert marker.exists() and not list(output.glob("recovered_*.csv"))
    assert recover.recover(run, stop, confirmed_stopped=True) == preview
    assert not marker.exists()
    assert (output / ".interrupted-deadbeef").read_text() == "Prior GPU hours 0.0"
    assert len(recover.read_rows(output / "recovered_deadbeef.csv")) == 1
    budget = TrainingBudget(root, 8.5, "Tesla T4")
    assert budget.prior == pytest.approx(3621 / 3600)
