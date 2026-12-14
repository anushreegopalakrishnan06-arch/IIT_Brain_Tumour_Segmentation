"""Reproducibility, CSV + TensorBoard (+ optional W&B) logging, and GPU-hour tracking."""

from __future__ import annotations

import csv
import datetime as dt
import os
import random
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml
from monai.utils import set_determinism
from torch.utils.tensorboard import SummaryWriter


def set_seed(seed: int) -> None:
    """Fix all random seeds for reproducible from-scratch training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_determinism(seed=seed)


def get_gpu_name() -> str:
    """Return active CUDA device name or CPU."""
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "CPU"


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class ExperimentLogger:
    """Logs per-epoch metrics to CSV & TensorBoard and tracks per-session GPU compute."""

    EPOCH_COLUMNS = [
        "epoch",
        "timestamp_utc",
        "session_id",
        "gpu_name",
        "epoch_duration_sec",
        "cumulative_gpu_hours",
        "lr",
        "train_loss",
        "train_patch_dice",
        "val_loss",
        "val_score_85",
        "val_score_wt",
        "val_score_tc",
        "val_score_et",
        "val_dice_wt",
        "val_dice_tc",
        "val_dice_et",
        "val_dice_mean",
        "val_hd95_wt_mm",
        "val_hd95_tc_mm",
        "val_hd95_et_mm",
        "val_lesion_sens",
        "val_fp_vol_cm3",
    ]

    SESSION_COLUMNS = [
        "session_id",
        "start_utc",
        "end_utc",
        "duration_sec",
        "duration_hours",
        "cumulative_gpu_hours",
        "gpu_name",
        "seed",
        "config_path",
        "start_epoch",
        "end_epoch",
        "selected_val_dice_mean",
    ]

    def __init__(
        self,
        exp_dir: str | Path,
        cfg: Dict[str, Any],
        config_path: str,
        use_wandb: bool = False,
    ) -> None:
        self.exp_dir = Path(exp_dir)
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        self.epochs_csv = self.exp_dir / "epochs.csv"
        self.sessions_csv = self.exp_dir / "sessions.csv"
        self.tb_dir = self.exp_dir / "tb"
        self.writer = SummaryWriter(log_dir=str(self.tb_dir))

        self.session_id = uuid.uuid4().hex[:8]
        self.gpu_name = get_gpu_name()
        self.seed = int(cfg["seed"])
        self.config_path = str(config_path)
        self.session_start_utc = utc_now_iso()

        # Save resolved configuration alongside logs
        with open(self.exp_dir / "config_resolved.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

        if not self.epochs_csv.exists():
            with open(self.epochs_csv, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(self.EPOCH_COLUMNS)

        if not self.sessions_csv.exists():
            with open(self.sessions_csv, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(self.SESSION_COLUMNS)

        self.wandb_run = None
        if use_wandb:
            try:
                import wandb

                self.wandb_run = wandb.init(
                    project="pixels-to-prognosis",
                    name=cfg.get("experiment_name", self.exp_dir.name),
                    config=cfg,
                    resume="allow",
                )
            except Exception as exc:
                print(f"[Warn] W&B disabled ({exc}); continuing with CSV + TensorBoard.")

    def log_epoch(self, row: Dict[str, Any]) -> None:
        ordered = [row.get(col, "") for col in self.EPOCH_COLUMNS]
        with open(self.epochs_csv, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(ordered)

        ep = int(row["epoch"])
        self.writer.add_scalar("loss/train", float(row["train_loss"]), ep)
        self.writer.add_scalar("time/cumulative_gpu_hours", float(row["cumulative_gpu_hours"]), ep)
        self.writer.add_scalar("train/lr", float(row["lr"]), ep)

        if row.get("val_dice_mean", "") != "":
            for key, tb_tag in [
                ("val_loss", "loss/val"),
                ("val_score_85", "val/score_85"),
                ("val_dice_wt", "val_dice/WT"),
                ("val_dice_tc", "val_dice/TC"),
                ("val_dice_et", "val_dice/ET"),
                ("val_dice_mean", "val_dice/mean"),
                ("val_lesion_sens", "val_lesion/sensitivity"),
                ("val_fp_vol_cm3", "val_lesion/fp_vol_cm3"),
            ]:
                val = row.get(key, "")
                if val != "" and np.isfinite(float(val)):
                    self.writer.add_scalar(tb_tag, float(val), ep)

        self.writer.flush()

        if self.wandb_run is not None:
            wb_payload = {
                k: float(v)
                for k, v in row.items()
                if k not in ("timestamp_utc", "session_id", "gpu_name") and v != "" and np.isfinite(float(v))
            }
            self.wandb_run.log(wb_payload, step=ep)

    def log_session(
        self,
        duration_sec: float,
        cumulative_gpu_hours: float,
        start_epoch: int,
        end_epoch: int,
        best_val_dice_mean: float,
    ) -> None:
        row = [
            self.session_id,
            self.session_start_utc,
            utc_now_iso(),
            round(duration_sec, 2),
            round(duration_sec / 3600.0, 5),
            round(cumulative_gpu_hours, 8),
            self.gpu_name,
            self.seed,
            self.config_path,
            start_epoch,
            end_epoch,
            round(best_val_dice_mean, 5),
        ]
        with open(self.sessions_csv, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)

    def close(self) -> None:
        self.writer.close()
        if self.wandb_run is not None:
            self.wandb_run.finish()
