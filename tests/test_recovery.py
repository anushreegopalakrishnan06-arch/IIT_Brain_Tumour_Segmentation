"""Crash recovery must preserve raw records and count the unfinished epoch."""

import hashlib

import pytest
import torch

from src.recover import recover
from src.utils.budget import TrainingBudget


def test_recover_after_disconnect(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    marker = tmp_path / ".training-active"
    marker.write_text("Prior GPU hours 0.0\n")
    (tmp_path / "training_progress.csv").write_text(
        "timestamp_utc,prior_gpu_hours,session_seconds,cumulative_gpu_hours\n"
        "2025-01-01T00:06:00Z,0.0,360,0.1\n")
    (tmp_path / "splits.csv").write_bytes(b"split")
    (run / "epochs.csv").write_text(
        "epoch,session_id,timestamp_utc,cumulative_gpu_hours,gpu_name\n"
        "1,ab123456,2025-01-01T00:03:00Z,0.05,Tesla T4\n")
    sessions = run / "sessions.csv"
    sessions.write_text("session_id,gpu_name,duration_sec,cumulative_gpu_hours\n")
    raw = sessions.read_bytes()
    ckpt = dict(epoch=1, seed=42, cumulative_gpu_hours=0.051, best_dice=0.7,
                split_hash=hashlib.sha256(b"split").hexdigest())
    torch.save(ckpt, run / "last.pt")
    with pytest.raises(ValueError, match="precedes"):
        recover(run, "2025-01-01T00:05:59Z", confirmed_stopped=True)
    end = "2025-01-01T00:06:30Z"
    with pytest.raises(ValueError, match="UTC offset"):
        recover(run, end[:-1])
    torch.save(dict(ckpt, epoch=2), run / "last.pt")
    with pytest.raises(ValueError, match="Checkpoint"):
        recover(run, end, confirmed_stopped=True)
    torch.save(ckpt, run / "last.pt")
    preview = recover(run, end)
    assert preview["duration_sec"] == 391 and preview["timing"] == "interrupted_upper_bound"
    assert marker.exists() and not list(run.glob("recovered_*.csv"))
    assert recover(run, end, confirmed_stopped=True) == preview
    assert (run / ".interrupted-ab123456").exists() and sessions.read_bytes() == raw
    assert TrainingBudget(tmp_path, 8.5, "Tesla T4").prior == pytest.approx(391 / 3600)
    with pytest.raises(FileNotFoundError):
        recover(run, end, confirmed_stopped=True)
