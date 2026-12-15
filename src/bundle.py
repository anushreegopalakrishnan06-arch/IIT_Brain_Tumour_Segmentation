"""Stage only final model outputs for the Kaggle Dataset."""

import argparse
import math
import shutil
from pathlib import Path

import pandas as pd
import torch
import yaml

from src.submission import file_digest, submission_cases, verify_submission_zip


def stage(data_root: Path, run: Path, destination: Path):
    root = run.parent
    submission = root / "submission"
    sources = [
        run / "best_model.pt", run / "epochs.csv", run / "sessions.csv",
        root / "preprocessing.csv", submission / "inference.csv",
        submission / "predictions.zip", run / "eval" / "validation_summary.csv",
    ]
    for source in sources:
        if not source.is_file() or source.stat().st_size == 0:
            raise FileNotFoundError(source)
    if (root / ".training-active").exists():
        raise RuntimeError("Resolve interrupted or active training before packaging")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Choose a new empty dataset directory to avoid stale or private files")
    inference = pd.read_csv(submission / "inference.csv").iloc[0]
    if not math.isfinite(inference.duration_sec) or not 0 < inference.duration_sec <= 3600:
        raise ValueError("Full test inference must finish within one hour. Try --no-tta.")
    evaluation = pd.read_csv(run / "eval" / "validation_summary.csv").iloc[0]
    digest = file_digest(run / "best_model.pt")
    if inference.checkpoint_sha256 != digest or evaluation.checkpoint_sha256 != digest:
        raise ValueError("Rerun evaluation and inference with the selected checkpoint")
    if inference.archive_sha256 != file_digest(submission / "predictions.zip"):
        raise ValueError("Prediction archive changed since inference")
    checkpoint = torch.load(sources[0], map_location="cpu", weights_only=True)
    cfg = yaml.safe_load((run / "config_resolved.yaml").read_text())
    if cfg != checkpoint["config"]:
        raise ValueError("Checkpoint and run configuration differ")
    epochs = pd.read_csv(run / "epochs.csv")
    sessions = pd.read_csv(run / "sessions.csv", dtype={"session_id": str})
    recovered = sorted(run.glob("recovered_*.csv"))
    if recovered:
        sessions["timing"] = "measured"
        frames = [pd.read_csv(path, dtype={"session_id": str}) for path in recovered]
        if not sessions.empty:
            frames.append(sessions)
        sessions = pd.concat(frames, ignore_index=True).sort_values("cumulative_gpu_hours")
        if sessions.session_id.duplicated().any():
            raise ValueError("Duplicate recovered session")
    if sessions.empty or not sessions.gpu_name.str.contains(r"\bT4\b").all():
        raise ValueError("Final training sessions must be on a T4")
    if sessions.cumulative_gpu_hours.max() > 9 or sessions.duration_sec.sum() > 9 * 3600:
        raise ValueError("Training exceeds 9 T4 GPU-hours")
    if epochs.empty or checkpoint["epoch"] not in epochs.epoch.values or epochs.epoch.duplicated().any():
        raise ValueError("Epoch log does not match checkpoint")
    if epochs[["train_loss", "val_loss", "val_dice_wt", "val_dice_tc", "val_dice_et"]].isna().any().any():
        raise ValueError("Missing per-epoch metrics")
    verify_submission_zip(submission / "predictions.zip", submission_cases(data_root))
    destination.mkdir(parents=True, exist_ok=True)
    for source in sources:
        if recovered and source.name == "sessions.csv":
            sessions.to_csv(destination / source.name, index=False)
        else:
            shutil.copyfile(source, destination / source.name)
    # Keep the full configuration with the checkpoint and provide a flat CSV for review.
    pd.json_normalize(cfg).to_csv(destination / "configuration.csv", index=False)
    print(f"Prepared {destination}. Review the session history before uploading.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    stage(args.data_root, args.run, args.destination)


if __name__ == "__main__":
    main()
