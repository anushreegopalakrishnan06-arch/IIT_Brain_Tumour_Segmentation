"""Account for elapsed T4 time across serial training sessions under one output root."""

import csv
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
        self.prior = 0.0
        if prior_hours is not None:
            if not math.isfinite(prior_hours) or prior_hours < 0:
                raise ValueError("Prior GPU hours must be finite and nonnegative")
            self.prior = prior_hours
        if self.marker.exists() and prior_hours is None:
            raise RuntimeError("Active or interrupted run. Stop other trainers, check runtime history "
                               "and supply --prior-gpu-hours with the total already used.")
        # Older versions reported totals per experiment. Sum session durations as a lower bound.
        seconds = 0.0
        for log in root.glob("*/sessions.csv"):
            with log.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    if row["gpu_name"] != "CPU":
                        seconds += float(row["duration_sec"])
                        self.prior = max(self.prior, float(row["cumulative_gpu_hours"]))
        self.prior = max(self.prior, seconds / 3600)

    def start(self):
        self.check_before_start()
        self.marker.write_text(f"Prior GPU hours {self.prior}\n")
        self.started = time.monotonic()

    def check_before_start(self):
        if self.prior >= self.cap:
            raise BudgetReached("No training budget left")

    def elapsed(self):
        return time.monotonic() - self.started

    def hours(self):
        return self.prior + (self.elapsed() / 3600 if self.gpu else 0)

    def check(self):
        if self.hours() >= self.cap:
            raise BudgetReached("Training time limit reached")

    def finish(self):
        self.marker.unlink()
