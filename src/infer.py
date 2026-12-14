"""Test-set inference and competition-compliant predictions.zip packaging & verification."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path
from typing import List

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from monai.inferers import SlidingWindowInferer
from tqdm import tqdm

from src.data.dataset import discover_test_cases
from src.data.transforms import load_and_preprocess_for_inference
from src.evaluate import predict_with_tta
from src.models.factory import build_model
from src.postprocess import probs_to_labels


def verify_submission_zip(zip_path: Path, expected_case_ids: List[str]) -> None:
    """Strictly verify predictions.zip structure, filenames, shapes, and label values."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        # Check flat structure (no folders)
        nested = [n for n in names if "/" in n or "\\" in n]
        if nested:
            raise AssertionError(f"Zip contains subfolders (not allowed): {nested[:5]}")

        expected_files = {f"{cid}.nii.gz" for cid in expected_case_ids}
        actual_files = set(names)
        missing = expected_files - actual_files
        extra = actual_files - expected_files
        if missing:
            raise AssertionError(f"Missing {len(missing)} test cases in zip: {sorted(missing)[:5]}")
        if extra:
            raise AssertionError(f"Unexpected {len(extra)} extra files in zip: {sorted(extra)[:5]}")

    print(f"Verified zip archive structure: {len(expected_files)} flat .nii.gz files matched 1:1.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run test-set inference and create predictions.zip.")
    parser.add_argument("--checkpoints", nargs="+", required=True, help="One or more .pt checkpoints (ensemble).")
    parser.add_argument("--data-root", type=str, required=True, help="Competition dataset root.")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for masks & zip.")
    parser.add_argument("--wt-thresh", type=float, default=None)
    parser.add_argument("--tc-thresh", type=float, default=None)
    parser.add_argument("--et-thresh", type=float, default=None)
    parser.add_argument("--min-wt-cc", type=int, default=None)
    parser.add_argument("--min-et-vox", type=int, default=None)
    parser.add_argument("--no-tta", action="store_true", help="Disable 4-flip TTA.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models = []
    cfgs = []
    for ckpt_path in args.checkpoints:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        cfg = ckpt["config"]
        m = build_model(cfg).to(device)
        m.load_state_dict(ckpt["model_state"])
        m.eval()
        models.append(m)
        cfgs.append(cfg)

    cfg0 = cfgs[0]
    target_mode = cfg0["model"].get("target_mode", "regions")
    icfg = cfg0.get("inference", {})
    pp_cfg = cfg0.get("postprocess", {})

    wt_thresh = args.wt_thresh if args.wt_thresh is not None else float(pp_cfg.get("wt_thresh", 0.50))
    tc_thresh = args.tc_thresh if args.tc_thresh is not None else float(pp_cfg.get("tc_thresh", 0.50))
    et_thresh = args.et_thresh if args.et_thresh is not None else float(pp_cfg.get("et_thresh", 0.50))
    min_wt_cc = args.min_wt_cc if args.min_wt_cc is not None else int(pp_cfg.get("min_wt_cc_voxels", 150))
    min_et_vox = args.min_et_vox if args.min_et_vox is not None else int(pp_cfg.get("min_et_voxels", 50))

    inferer = SlidingWindowInferer(
        roi_size=tuple(icfg.get("sw_roi_size", [128, 128, 128])),
        sw_batch_size=int(icfg.get("sw_batch_size", 4)),
        overlap=float(icfg.get("sw_overlap", 0.5)),
        mode="gaussian",
    )

    test_cases = discover_test_cases(args.data_root)
    out_dir = Path(args.output_dir)
    masks_dir = out_dir / "test_masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    use_tta = (not args.no_tta) and bool(icfg.get("tta_flips", True))
    use_amp = bool(cfg0["training"].get("amp", True)) and device.type == "cuda"

    for rec in tqdm(test_cases, desc=f"Inferring {len(test_cases)} test cases"):
        tensor, orig_shape, bbox, ref_img = load_and_preprocess_for_inference(
            rec["image"],
            crop_foreground=bool(cfg0["preprocessing"].get("crop_foreground", True)),
            normalize_nonzero=bool(cfg0["preprocessing"].get("normalize_nonzero", True)),
        )
        tensor_dev = tensor.to(device)

        ens_probs = None
        for model in models:
            probs_crop = predict_with_tta(
                model, inferer, tensor_dev, target_mode=target_mode, use_tta=use_tta, use_amp=use_amp
            )
            ens_probs = probs_crop if ens_probs is None else (ens_probs + probs_crop)
        ens_probs /= float(len(models))

        full_probs = np.zeros((ens_probs.shape[0], *orig_shape), dtype=np.float32)
        full_probs[:, bbox[0], bbox[1], bbox[2]] = ens_probs

        pred_mask = probs_to_labels(
            full_probs,
            target_mode=target_mode,
            wt_thresh=wt_thresh,
            tc_thresh=tc_thresh,
            et_thresh=et_thresh,
            min_wt_cc_voxels=min_wt_cc,
            min_et_voxels=min_et_vox,
        )

        # Strict sanity checks required by submission format
        assert pred_mask.shape == orig_shape, f"Shape mismatch: {pred_mask.shape} != {orig_shape}"
        assert set(np.unique(pred_mask).tolist()).issubset({0, 1, 2, 3}), "Invalid labels found!"

        out_path = masks_dir / f"{rec['case_id']}.nii.gz"
        out_nii = nib.Nifti1Image(pred_mask, affine=ref_img.affine)
        out_nii.header.set_zooms(ref_img.header.get_zooms()[:3])
        out_nii.set_sform(ref_img.get_sform(), code=int(ref_img.header["sform_code"]))
        out_nii.set_qform(ref_img.get_qform(), code=int(ref_img.header["qform_code"]))
        out_nii.set_data_dtype(np.uint8)
        nib.save(out_nii, str(out_path))

    zip_path = out_dir / "predictions.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rec in test_cases:
            fname = f"{rec['case_id']}.nii.gz"
            zf.write(masks_dir / fname, arcname=fname)

    verify_submission_zip(zip_path, [r["case_id"] for r in test_cases])
    print(f"Submission archive ready: {zip_path}")


if __name__ == "__main__":
    main()
