"""Training pipeline for Pixels to Prognosis (from scratch, T4 GPU-hour budget aware)."""

from __future__ import annotations

import argparse
import math
import csv
import hashlib
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml
from monai.data import DataLoader, PersistentDataset
from monai.inferers import SlidingWindowInferer
from monai.transforms import Compose
from tqdm import tqdm

from src.data.dataset import create_stratified_splits, inspect_dataset, load_fold_records
from src.data.transforms import get_base_preprocess_transforms, get_train_aug_transforms
from src.losses.segmentation_loss import build_loss
from src.metrics.competition_metrics import aggregate_case_metrics, evaluate_case
from src.models.factory import build_model
from src.postprocess import probs_to_labels
from src.utils.budget import TrainingBudget, BudgetReached
from src.utils.tracking import ExperimentLogger, get_gpu_name, set_seed, utc_now_iso


def build_cosine_warmup_scheduler(optimizer, warmup_epochs: int, total_epochs: int):
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return max(1e-2, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def region_tensor_to_discrete_gt(label_tensor: torch.Tensor, target_mode: str) -> np.ndarray:
    """Convert GT label tensor (C, H, W, D) back to discrete {0,1,2,3} numpy array."""
    arr = label_tensor.detach().cpu().numpy()
    if target_mode == "regions":
        wt = arr[0] > 0.5
        tc = arr[1] > 0.5
        et = arr[2] > 0.5
        gt = np.zeros(wt.shape, dtype=np.uint8)
        gt[wt] = 2
        gt[tc] = 1
        gt[et] = 3
        return gt
    return arr[0].astype(np.uint8)


def validate_epoch(
    model: torch.nn.Module,
    val_loader: DataLoader,
    inferer: SlidingWindowInferer,
    criterion: torch.nn.Module,
    device: torch.device,
    cfg: Dict[str, Any],
    budget: TrainingBudget,
) -> Dict[str, float]:
    model.eval()
    target_mode = cfg["model"].get("target_mode", "regions")
    pp_cfg = cfg.get("postprocess", {})
    use_amp = bool(cfg["training"].get("amp", True)) and device.type == "cuda"

    val_losses = []
    case_metrics = []

    with torch.no_grad():
        for batch in val_loader:
            budget.check()
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = inferer(images, model)
                if isinstance(logits, (list, tuple)):
                    logits = logits[0]
                elif logits.ndim == 6:
                    logits = logits[:, 0]
                loss = criterion(logits, labels)
            val_losses.append(float(loss.item()))

            if target_mode == "regions":
                probs = torch.sigmoid(logits[0]).float().cpu().numpy()
            else:
                probs = torch.softmax(logits[0], dim=0).float().cpu().numpy()

            pred_mask = probs_to_labels(
                probs,
                target_mode=target_mode,
                wt_thresh=float(pp_cfg.get("wt_thresh", 0.5)),
                tc_thresh=float(pp_cfg.get("tc_thresh", 0.5)),
                et_thresh=float(pp_cfg.get("et_thresh", 0.5)),
                min_wt_cc_voxels=int(pp_cfg.get("min_wt_cc_voxels", 150)),
                min_et_voxels=int(pp_cfg.get("min_et_voxels", 50)),
            )
            gt_mask = region_tensor_to_discrete_gt(labels[0], target_mode=target_mode)
            case_metrics.append(evaluate_case(pred_mask, gt_mask, spacing=tuple(batch["spacing"][0].tolist())))

    summary = aggregate_case_metrics(case_metrics)
    summary["val_loss"] = float(np.mean(val_losses))
    return summary


def save_checkpoint(state: dict, path: Path):
    pending = path.with_suffix(".tmp")
    torch.save(state, pending)
    pending.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 3D glioma segmentation model from scratch.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--data-root", type=str, required=True, help="Path to competition dataset.")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Root outputs directory.")
    parser.add_argument("--cache-dir", type=str, default=None, help="Override MONAI persistent cache dir.")
    parser.add_argument("--resume", action="store_true", help="Resume from outputs/<exp>/last.pt if present.")
    parser.add_argument("--expect-epoch", type=int, help="Require --resume and a checkpoint at exactly this epoch")
    parser.add_argument("--stop-at", type=int, help="Last epoch to run without changing the LR schedule")
    parser.add_argument("--patience", type=int, help="Stop after this many validations without a better score")
    parser.add_argument("--inspect-only", action="store_true", help="Only inspect dataset and build splits.")
    parser.add_argument("--prior-gpu-hours", type=float, help="Total previously used T4 hours, including interruptions")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    total_epochs = int(cfg["training"].get("epochs", 180))
    stop_at = args.stop_at if args.stop_at is not None else total_epochs
    if not 1 <= stop_at <= total_epochs:
        parser.error("--stop-at must be within the configured schedule")
    if args.patience is not None and (args.patience < 1 or cfg["training"].get("val_interval") != 1):
        parser.error("--patience needs a positive count and validation every epoch")
    if args.expect_epoch is not None and (not args.resume or args.expect_epoch < 1 or args.inspect_only):
        parser.error("--expect-epoch requires a positive epoch and --resume")

    seed = int(cfg["seed"])
    set_seed(seed)

    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    exp_name = cfg.get("experiment_name", Path(args.config).stem)
    exp_dir = output_dir / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    splits_csv = output_dir / "splits.csv"
    if args.expect_epoch is not None:
        for required in [splits_csv, exp_dir / "last.pt", exp_dir / "best_model.pt",
                         exp_dir / "epochs.csv", exp_dir / "sessions.csv"]:
            if not required.is_file():
                raise FileNotFoundError(f"Missing {required.name}. Refusing to start a fresh run.")
    if args.inspect_only or not splits_csv.exists():
        started = time.monotonic()
        inspect_dataset(data_root)
    if not splits_csv.exists():
        create_stratified_splits(
            data_root=data_root,
            output_csv=splits_csv,
            num_folds=int(cfg["data"].get("num_folds", 5)),
            seed=seed,
        )
        with (output_dir / "preprocessing.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["timestamp_utc", "inspection_and_split_sec"])
            writer.writerow([utc_now_iso(), round(time.monotonic() - started, 3)])

    if args.inspect_only:
        return

    val_fold = int(cfg["data"].get("val_fold", 0))
    train_records, val_records = load_fold_records(data_root, splits_csv, val_fold=val_fold)
    print(f"Fold {val_fold}: {len(train_records)} train cases, {len(val_records)} val cases")

    target_mode = cfg["model"].get("target_mode", "regions")
    crop_fg = bool(cfg["preprocessing"].get("crop_foreground", True))
    norm_nz = bool(cfg["preprocessing"].get("normalize_nonzero", True))

    import nibabel as nib
    for record in val_records:
        record["spacing"] = np.asarray(nib.load(record["label"]).header.get_zooms()[:3], dtype=np.float32)

    cache_root = Path(args.cache_dir) if args.cache_dir else None
    cache_key = f"fold{val_fold}_{target_mode}_{crop_fg}_{norm_nz}"
    train_cache = cache_root / f"train_{cache_key}" if cache_root else None
    val_cache = cache_root / f"val_{cache_key}" if cache_root else None

    base_tf = get_base_preprocess_transforms(
        target_mode=target_mode,
        crop_foreground=crop_fg,
        normalize_nonzero=norm_nz,
        is_train_or_val=True,
    )
    aug_tf = get_train_aug_transforms(
        patch_size=cfg["preprocessing"].get("patch_size", [128, 128, 128]),
        samples_per_volume=int(cfg["preprocessing"].get("samples_per_volume", 2)),
        pos_weight=float(cfg["preprocessing"].get("pos_sample_weight", 2.0)),
        neg_weight=float(cfg["preprocessing"].get("neg_sample_weight", 1.0)),
        target_mode=target_mode,
    )

    train_ds = PersistentDataset(
        data=train_records,
        transform=Compose([*base_tf.transforms, *aug_tf.transforms]),
        cache_dir=train_cache,
    )
    val_ds = PersistentDataset(
        data=val_records,
        transform=base_tf,
        cache_dir=val_cache,
    )

    num_workers = int(cfg["data"].get("num_workers", 2))
    batch_size = int(cfg["training"].get("batch_size", 2))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tcfg = cfg["training"]
    budget = TrainingBudget(output_dir, float(tcfg.get("max_gpu_hours", 8.5)),
                            get_gpu_name(), args.prior_gpu_hours)
    split_hash = hashlib.sha256(splits_csv.read_bytes()).hexdigest()
    model = build_model(cfg).to(device)
    criterion = build_loss(cfg)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg.get("lr", 3e-4)),
        weight_decay=float(tcfg.get("weight_decay", 1e-4)),
    )
    warmup_epochs = int(tcfg.get("warmup_epochs", 10))
    scheduler = build_cosine_warmup_scheduler(optimizer, warmup_epochs, total_epochs)

    use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    icfg = cfg.get("inference", {})
    inferer = SlidingWindowInferer(
        roi_size=tuple(icfg.get("sw_roi_size", [128, 128, 128])),
        sw_batch_size=int(icfg.get("sw_batch_size", 4)),
        overlap=float(icfg.get("sw_overlap", 0.5)),
        mode="gaussian",
    )

    start_epoch = 1
    best_epoch = 0
    best_dice = -1.0
    best_rank = (-1.0, -1.0)
    last_ckpt_path = exp_dir / "last.pt"
    best_ckpt_path = exp_dir / "best_model.pt"

    if last_ckpt_path.exists() and not args.resume:
        raise ValueError("Existing checkpoint found. Use --resume to preserve this run.")
    if args.resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location="cpu", weights_only=True)
        if ckpt["config"] != cfg or ckpt.get("split_hash") != split_hash:
            raise ValueError("Configuration or split changed. Use the original run files to resume.")
        if args.expect_epoch is not None and ckpt["epoch"] != args.expect_epoch:
            raise ValueError("Unexpected resume epoch. Check the private checkpoint.")
        if args.patience is not None or args.expect_epoch is not None:
            selected = torch.load(best_ckpt_path, map_location="cpu", weights_only=True)
            best_epoch = int(selected["epoch"])
            if (selected["config"] != cfg or not 1 <= best_epoch <= ckpt["epoch"]
                    or selected["best_rank"] != ckpt["best_rank"]):
                raise ValueError("Selected and latest checkpoints disagree")
            del selected
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        if "scaler_state" in ckpt and use_amp:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_dice = float(ckpt.get("best_dice", -1.0))
        best_rank = tuple(ckpt["best_rank"])
        budget.prior = max(budget.prior, float(ckpt["cumulative_gpu_hours"]))
        del ckpt
        print(
            f"Resumed from {last_ckpt_path} at epoch {start_epoch} "
            f"(best_dice={best_dice:.4f}, cumulative_gpu_hours={budget.prior:.3f}h)"
        )

    if args.patience and start_epoch - 1 - best_epoch >= args.patience:
        print("Early stopping already reached in the previous session.")
        return
    if start_epoch > stop_at or budget.prior >= budget.cap:
        print("Training already complete or budget exhausted.")
        return
    logger = ExperimentLogger(
        exp_dir=exp_dir,
        cfg=cfg,
        config_path=args.config,
        use_wandb=bool(tcfg.get("use_wandb", False)),
    )

    grad_accum = int(tcfg.get("grad_accum_steps", 1))
    grad_clip = float(tcfg.get("grad_clip_norm", 1.0))
    val_interval = int(tcfg.get("val_interval", 5))

    budget.start()
    last_completed_epoch = start_epoch - 1

    try:
        for epoch in range(start_epoch, stop_at + 1):
            budget.check()
            ep_start = time.monotonic()
            epoch_lr = optimizer.param_groups[0]["lr"]
            # Repeat the same shuffle and random transforms after an epoch-boundary restart.
            set_seed(seed + epoch)
            train_ds.transform.set_random_state(seed=seed + epoch)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            num_steps = 0
            patch_dice = 0.0

            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{stop_at}", leave=False)
            for step_idx, batch in enumerate(pbar):
                budget.check()
                images = batch["image"].to(device)
                labels = batch["label"].to(device)

                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    preds = model(images)
                    group_size = min(grad_accum, len(train_loader) - step_idx // grad_accum * grad_accum)
                    loss = criterion(preds, labels) / group_size

                with torch.no_grad():
                    main_head = preds[0] if isinstance(preds, (list, tuple)) else preds
                    if main_head.ndim == 6:
                        main_head = main_head[:, 0]
                    if target_mode == "regions":
                        pred = main_head > 0
                        truth = labels > 0.5
                    else:
                        pred = main_head.argmax(1, keepdim=True) > 0
                        truth = labels > 0
                    dims = (2, 3, 4)
                    patch_dice += ((2 * (pred & truth).sum(dims) + 1e-6) /
                                   (pred.sum(dims) + truth.sum(dims) + 1e-6)).mean().item()

                scaler.scale(loss).backward()

                if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(train_loader):
                    if grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

                running_loss += float(loss.item() * group_size)
                num_steps += 1
                pbar.set_postfix(loss=f"{running_loss / num_steps:.4f}")

            scheduler.step()
            train_loss = running_loss / max(1, num_steps)

            val_metrics: Dict[str, Any] = {}
            if epoch == 1 or epoch % val_interval == 0 or epoch == stop_at:
                val_metrics = validate_epoch(model, val_loader, inferer, criterion, device, cfg, budget)
                val_dice_mean = val_metrics["dice_mean"]
                print(
                    f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | val_loss={val_metrics['val_loss']:.4f} | "
                    f"WT={val_metrics['dice_wt']:.4f} TC={val_metrics['dice_tc']:.4f} ET={val_metrics['dice_et']:.4f} "
                    f"(Mean={val_dice_mean:.4f}) | LesionSens={val_metrics['lesion_sensitivity']:.3f} "
                    f"FP={val_metrics['fp_vol_cm3']:.2f}cm3 | Score={val_metrics['score_85']:.3f}/85"
                )

                rank = (val_metrics["score_85"], val_metrics["score_et"])
                if rank > best_rank:
                    best_epoch = epoch
                    best_rank = rank
                    best_dice = val_dice_mean
                    save_checkpoint(
                        {
                            "epoch": epoch,
                            "model_state": model.state_dict(),
                            "config": cfg,
                            "seed": seed,
                            "best_dice": best_dice,
                            "best_rank": best_rank,
                            "val_metrics": val_metrics,
                            "cumulative_gpu_hours": budget.hours(),
                        },
                        best_ckpt_path,
                    )
                    print(f"  -> Saved new best model (mean Dice = {best_dice:.4f})")
            else:
                print(f"Epoch {epoch:03d} | train_loss={train_loss:.4f} | lr={optimizer.param_groups[0]['lr']:.2e}")

            ep_duration = time.monotonic() - ep_start
            last_completed_epoch = epoch

            logger.log_epoch(
                {
                    "epoch": epoch,
                    "timestamp_utc": utc_now_iso(),
                    "session_id": logger.session_id,
                    "gpu_name": logger.gpu_name,
                    "epoch_duration_sec": round(ep_duration, 2),
                    "cumulative_gpu_hours": round(budget.hours(), 7),
                    "lr": epoch_lr,
                    "train_patch_dice": round(patch_dice / num_steps, 5),
                    "train_loss": round(train_loss, 5),
                    "val_score_85": round(val_metrics["score_85"], 6) if val_metrics else "",
                    **{f"val_score_{reg}": round(val_metrics[f"score_{reg}"], 6)
                       for reg in ("wt", "tc", "et") if val_metrics},
                    "val_loss": round(val_metrics["val_loss"], 5) if val_metrics else "",
                    "val_dice_wt": round(val_metrics["dice_wt"], 5) if val_metrics else "",
                    "val_dice_tc": round(val_metrics["dice_tc"], 5) if val_metrics else "",
                    "val_dice_et": round(val_metrics["dice_et"], 5) if val_metrics else "",
                    "val_dice_mean": round(val_metrics["dice_mean"], 5) if val_metrics else "",
                    "val_hd95_wt_mm": round(val_metrics["hd95_wt_finite_mean"], 3) if val_metrics else "",
                    "val_hd95_tc_mm": round(val_metrics["hd95_tc_finite_mean"], 3) if val_metrics else "",
                    "val_hd95_et_mm": round(val_metrics["hd95_et_finite_mean"], 3) if val_metrics else "",
                    "val_lesion_sens": round(val_metrics["lesion_sensitivity"], 4) if val_metrics else "",
                    "val_fp_vol_cm3": round(val_metrics["fp_vol_cm3"], 4) if val_metrics else "",
                }
            )

            save_checkpoint(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "split_hash": split_hash,
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "scaler_state": scaler.state_dict(),
                    "config": cfg,
                    "seed": seed,
                    "best_dice": best_dice,
                    "best_rank": best_rank,
                    "cumulative_gpu_hours": budget.hours(),
                },
                last_ckpt_path,
            )
            if args.patience and epoch - best_epoch >= args.patience:
                print(f"Early stopping at epoch {epoch}. Best epoch {best_epoch}.")
                break
    except BudgetReached as exc:
        print(f"{exc}. Retaining the last complete epoch.")
    finally:
        session_duration = budget.elapsed()
        logger.log_session(
            duration_sec=session_duration,
            cumulative_gpu_hours=budget.hours(),
            start_epoch=start_epoch,
            end_epoch=last_completed_epoch,
            best_val_dice_mean=best_dice,
        )
        budget.finish()
        logger.close()


if __name__ == "__main__":
    main()
