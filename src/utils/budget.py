"""Account for elapsed T4 time across serial training sessions under one output root."""

import csv
import datetime as dt
import math
import time
from pathlib import Path


class BudgetReached(Exception):
    """Stop at a batch boundary and keep the last complete checkpoint."""


class TrainingBudget:
    def __init__(self, root: Path, cap: float, device: str, prior_hours: float | None = None):
        if not 0 < cap <= 9:
            raise ValueError("Training cap must be positive and at most 9 T4 GPU-hours")
        if device != "CPU" and "T4" not in device.split():
            raise ValueError(f"Final training requires a single T4, detected {device}")
        self.gpu = device != "CPU"
        self.cap = cap
        self.marker = root / ".training-active"
        self.progress = root / "training_progress.csv"
        self.recovering = self.marker.exists()
        self.prior = 0.0
        if prior_hours is not None:
            if not math.isfinite(prior_hours) or prior_hours < 0:
                raise ValueError("Prior GPU hours must be finite and nonnegative")
            self.prior = prior_hours
        if self.recovering and prior_hours is None:
            raise RuntimeError("Active or interrupted run. Stop other trainers, check runtime history "
                               "and supply --prior-gpu-hours with the total already used.")
        # Older versions reported totals per experiment. Sum session durations as a lower bound.
        seconds = 0.0
        for log in [*root.glob("*/sessions.csv"), *root.glob("*/recovered_*.csv")]:
            with log.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    if row["gpu_name"] != "CPU":
                        seconds += float(row["duration_sec"])
                        self.prior = max(self.prior, float(row["cumulative_gpu_hours"]))
        self.prior = max(self.prior, seconds / 3600)
        if self.progress.exists():
            with self.progress.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    hours = float(row["cumulative_gpu_hours"])
                    if not math.isfinite(hours) or hours < 0:
                        raise ValueError("Check the private training progress log")
                    self.prior = max(self.prior, hours)

    def start(self):
        self.check_before_start()
        with self.marker.open("w" if self.recovering else "x") as stream:
            stream.write(f"Prior GPU hours {self.prior}\n")
        self.started = time.monotonic()
        self.last_record = -60.0
        self.record_progress()

    def record_progress(self):
        """Keep a private lower bound if the VM disappears before session logging."""
        elapsed = self.elapsed()
        if not self.gpu or elapsed - self.last_record < 60:
            return
        with self.progress.open("a", newline="") as stream:
            writer = csv.writer(stream)
            if stream.tell() == 0:
                writer.writerow(["timestamp_utc", "prior_gpu_hours", "session_seconds", "cumulative_gpu_hours"])
            writer.writerow([dt.datetime.now(dt.timezone.utc).isoformat(), self.prior,
                             round(elapsed, 3), self.prior + elapsed / 3600])
        self.last_record = elapsed

    def check_before_start(self):
        if self.prior >= self.cap:
            raise BudgetReached("No training budget left")

    def elapsed(self):
        return time.monotonic() - self.started

    def hours(self):
        return self.prior + (self.elapsed() / 3600 if self.gpu else 0)

    def check(self):
        self.record_progress()
        if self.hours() >= self.cap:
            raise BudgetReached("Training time limit reached")

    def finish(self):
        self.marker.unlink()
