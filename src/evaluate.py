"""Validation evaluation, per-case error analysis, and post-processing threshold tuning."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from monai.inferers import SlidingWindowInferer
from tqdm import tqdm

from src.data.dataset import load_fold_records
from src.data.transforms import load_and_preprocess_for_inference
from src.metrics.competition_metrics import aggregate_case_metrics, evaluate_case
from src.models.factory import build_model
from src.postprocess import probs_to_labels


def predict_with_tta(
    model: torch.nn.Module,
    inferer: SlidingWindowInferer,
    volume: torch.Tensor,
    target_mode: str,
    use_tta: bool = True,
    use_amp: bool = True,
) -> np.ndarray:
    """Run sliding-window inference with optional 4-flip TTA (identity + 3 axis flips)."""
    flip_axes = [None]
    if use_tta:
        flip_axes.extend([[2], [3], [4]])

    prob_sum = None
    with torch.no_grad():
        for axes in flip_axes:
            inp = torch.flip(volume, dims=axes) if axes is not None else volume
            with torch.amp.autocast(device_type=volume.device.type, enabled=use_amp):
                logits = inferer(inp, model)
                if isinstance(logits, (list, tuple)):
                    logits = logits[0]
                elif logits.ndim == 6:
                    logits = logits[:, 0]

            if axes is not None:
                logits = torch.flip(logits, dims=axes)

            probs = (
                torch.sigmoid(logits[0])
                if target_mode == "regions"
                else torch.softmax(logits[0], dim=0)
            )
            probs_np = probs.float().cpu().numpy()
            prob_sum = probs_np if prob_sum is None else (prob_sum + probs_np)

    return prob_sum / float(len(flip_axes))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate model on validation split and analyze errors.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt")
    parser.add_argument("--data-root", type=str, required=True, help="Competition dataset root")
    parser.add_argument("--splits-csv", type=str, required=True, help="Path to splits.csv")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to write metrics & preds")
    parser.add_argument("--val-fold", type=int, default=None, help="Override validation fold")
    parser.add_argument("--no-tta", action="store_true", help="Disable flip TTA")
    parser.add_argument("--tune-postprocess", action="store_true", help="Grid-search post-processing thresholds")
    parser.add_argument("--save-val-preds", action="store_true", help="Save predicted NIfTI masks for 3D Slicer")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    val_fold = int(args.val_fold if args.val_fold is not None else cfg["data"].get("val_fold", 0))
    target_mode = cfg["model"].get("target_mode", "regions")

    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    icfg = cfg.get("inference", {})
    inferer = SlidingWindowInferer(
        roi_size=tuple(icfg.get("sw_roi_size", [128, 128, 128])),
        sw_batch_size=int(icfg.get("sw_batch_size", 4)),
        overlap=float(icfg.get("sw_overlap", 0.5)),
        mode="gaussian",
    )

    _, val_records = load_fold_records(args.data_root, args.splits_csv, val_fold=val_fold)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_val_preds:
        (out_dir / "val_preds").mkdir(parents=True, exist_ok=True)

    pp_cfg = cfg.get("postprocess", {})
    use_tta = (not args.no_tta) and bool(icfg.get("tta_flips", True))
    use_amp = bool(cfg["training"].get("amp", True)) and device.type == "cuda"

    cached_probs: List[Dict] = []
    case_rows: List[Dict] = []

    for rec in tqdm(val_records, desc="Evaluating validation fold"):
        tensor, orig_shape, bbox, ref_img = load_and_preprocess_for_inference(
            rec["image"],
            crop_foreground=bool(cfg["preprocessing"].get("crop_foreground", True)),
            normalize_nonzero=bool(cfg["preprocessing"].get("normalize_nonzero", True)),
        )
        probs_crop = predict_with_tta(
            model, inferer, tensor.to(device), target_mode=target_mode, use_tta=use_tta, use_amp=use_amp
        )

        # Paste probabilities back into native (240, 240, 155) grid for exact metric evaluation
        full_probs = np.zeros((probs_crop.shape[0], *orig_shape), dtype=np.float32)
        full_probs[:, bbox[0], bbox[1], bbox[2]] = probs_crop

        gt_nii = nib.load(rec["label"])
        gt_mask = np.asarray(gt_nii.dataobj, dtype=np.uint8)
        spacing = tuple(float(z) for z in gt_nii.header.get_zooms()[:3])

        pred_mask = probs_to_labels(
            full_probs,
            target_mode=target_mode,
            wt_thresh=float(pp_cfg.get("wt_thresh", 0.5)),
            tc_thresh=float(pp_cfg.get("tc_thresh", 0.5)),
            et_thresh=float(pp_cfg.get("et_thresh", 0.5)),
            min_wt_cc_voxels=int(pp_cfg.get("min_wt_cc_voxels", 150)),
            min_et_voxels=int(pp_cfg.get("min_et_voxels", 50)),
        )

        metrics = evaluate_case(pred_mask, gt_mask, spacing=spacing)
        metrics["case_id"] = rec["case_id"]
        metrics["gt_et_voxels"] = int(np.sum(gt_mask == 3))
        metrics["pred_et_voxels"] = int(np.sum(pred_mask == 3))
        case_rows.append(metrics)

        if args.save_val_preds:
            out_nii = nib.Nifti1Image(pred_mask, affine=ref_img.affine)
            out_nii.header.set_zooms(ref_img.header.get_zooms()[:3])
            out_nii.set_sform(ref_img.get_sform(), code=int(ref_img.header["sform_code"]))
            out_nii.set_qform(ref_img.get_qform(), code=int(ref_img.header["qform_code"]))
            out_nii.set_data_dtype(np.uint8)
            nib.save(out_nii, str(out_dir / "val_preds" / f"{rec['case_id']}.nii.gz"))

        if args.tune_postprocess:
            cached_probs.append({"probs": full_probs, "gt": gt_mask, "spacing": spacing})

    df = pd.DataFrame(case_rows).sort_values("dice_mean", ascending=True)
    df.to_csv(out_dir / "val_case_metrics.csv", index=False)

    summary = aggregate_case_metrics(case_rows)
    print("\n=== Validation Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    print("\nWorst 5 cases (for Technical Report failure analysis):")
    print(df[["case_id", "dice_wt", "dice_tc", "dice_et", "hd95_et", "fp_vol_cm3"]].head(5).to_string(index=False))

    if args.tune_postprocess and cached_probs:
        print("\n=== Grid-searching post-processing parameters ===")
        best_score = -1.0
        best_params = None
        for min_wt in [50, 100, 150, 250]:
            for min_et in [0, 25, 50, 100]:
                for et_th in [0.40, 0.50, 0.60]:
                    trial_metrics = []
                    for item in cached_probs:
                        pm = probs_to_labels(
                            item["probs"],
                            target_mode=target_mode,
                            wt_thresh=0.50,
                            tc_thresh=0.50,
                            et_thresh=et_th,
                            min_wt_cc_voxels=min_wt,
                            min_et_voxels=min_et,
                        )
                        trial_metrics.append(evaluate_case(pm, item["gt"], spacing=item["spacing"]))
                    agg = aggregate_case_metrics(trial_metrics)
                    # Weighted proxy favoring ET + Dice + FP control
                    proxy = (
                        0.30 * agg["dice_wt"]
                        + 0.30 * agg["dice_tc"]
                        + 0.40 * agg["dice_et"]
                        + 0.10 * agg["lesion_sensitivity"]
                        - 0.02 * agg["fp_vol_cm3"]
                    )
                    if proxy > best_score:
                        best_score = proxy
                        best_params = (min_wt, min_et, et_th, agg)
        if best_params:
            min_wt, min_et, et_th, agg = best_params
            print(
                f"Best post-processing: min_wt_cc_voxels={min_wt}, min_et_voxels={min_et}, "
                f"et_thresh={et_th:.2f} -> WT={agg['dice_wt']:.4f}, TC={agg['dice_tc']:.4f}, "
                f"ET={agg['dice_et']:.4f}, Sens={agg['lesion_sensitivity']:.4f}, FP={agg['fp_vol_cm3']:.3f}cm3"
            )


if __name__ == "__main__":
    main()
