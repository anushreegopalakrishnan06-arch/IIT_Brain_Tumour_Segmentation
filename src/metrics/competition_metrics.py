"""Exact per-case evaluation metrics for Pixels to Prognosis.

Computes:
  - Per-region Dice (WT, TC, ET) with competition empty-region rules
  - Per-region 95th-percentile Hausdorff Distance (HD95 in mm) via exact EDT surface distances
  - Lesion-wise sensitivity (connected components of WT)
  - False-positive volume (cm^3) and FP-control score
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy import ndimage


def extract_regions(mask: np.ndarray) -> Dict[str, np.ndarray]:
    """Extract boolean masks for WT (1+2+3), TC (1+3), and ET (3)."""
    return {
        "WT": (mask == 1) | (mask == 2) | (mask == 3),
        "TC": (mask == 1) | (mask == 3),
        "ET": mask == 3,
    }


def compute_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice score with competition empty-region handling."""
    p_sum = int(np.sum(pred))
    g_sum = int(np.sum(gt))
    if p_sum == 0 and g_sum == 0:
        return 1.0
    if p_sum == 0 or g_sum == 0:
        return 0.0
    inter = int(np.sum(pred & gt))
    return float(2.0 * inter / (p_sum + g_sum))


def _surface_voxels(mask: np.ndarray) -> np.ndarray:
    """Extract 6-connected boundary voxels of a 3D binary mask."""
    struct = ndimage.generate_binary_structure(rank=3, connectivity=1)
    eroded = ndimage.binary_erosion(mask, structure=struct, border_value=0)
    return mask ^ eroded


def compute_hd95_mm(
    pred: np.ndarray,
    gt: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> float:
    """Compute symmetric 95th-percentile Hausdorff distance in millimetres.

    Returns 0.0 when both masks are empty, and np.inf when exactly one is empty.
    """
    p_empty = not np.any(pred)
    g_empty = not np.any(gt)
    if p_empty and g_empty:
        return 0.0
    if p_empty or g_empty:
        return float("inf")

    p_surf = _surface_voxels(pred)
    g_surf = _surface_voxels(gt)
    if not np.any(p_surf):
        p_surf = pred
    if not np.any(g_surf):
        g_surf = gt

    # Exact Euclidean distance in mm from every voxel to the opposite surface
    dt_to_gt = ndimage.distance_transform_edt(~g_surf, sampling=spacing)
    dt_to_pred = ndimage.distance_transform_edt(~p_surf, sampling=spacing)

    d_p_to_g = dt_to_gt[p_surf]
    d_g_to_p = dt_to_pred[g_surf]
    all_dists = np.concatenate([d_p_to_g, d_g_to_p])
    return float(np.percentile(all_dists, 95))


def compute_lesion_metrics(
    pred_wt: np.ndarray,
    gt_wt: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Dict[str, float]:
    """Compute lesion-wise sensitivity and false-positive volume (cm^3) on WT mask."""
    conn = np.ones((3, 3, 3), dtype=np.int32)  # 26-connectivity
    gt_cc, num_gt = ndimage.label(gt_wt, structure=conn)
    pred_cc, num_pred = ndimage.label(pred_wt, structure=conn)

    # Lesion-wise sensitivity
    if num_gt == 0:
        lesion_sens = 1.0 if num_pred == 0 else 0.0
    else:
        detected = 0
        for lesion_idx in range(1, num_gt + 1):
            if np.any(pred_wt & (gt_cc == lesion_idx)):
                detected += 1
        lesion_sens = float(detected / num_gt)

    # False-positive volume: predicted WT components with zero overlap with any GT lesion
    voxel_vol_cm3 = float(spacing[0] * spacing[1] * spacing[2]) / 1000.0
    fp_voxels = 0
    for pred_idx in range(1, num_pred + 1):
        comp = pred_cc == pred_idx
        if not np.any(gt_wt & comp):
            fp_voxels += int(np.sum(comp))

    fp_vol_cm3 = float(fp_voxels * voxel_vol_cm3)
    fp_score_10 = float(10.0 * max(0.0, 1.0 - fp_vol_cm3 / 10.0))

    return {
        "lesion_sensitivity": lesion_sens,
        "lesion_sens_score_10": float(10.0 * lesion_sens),
        "fp_vol_cm3": fp_vol_cm3,
        "fp_score_10": fp_score_10,
        "num_gt_lesions": int(num_gt),
        "num_pred_lesions": int(num_pred),
    }


def evaluate_case(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Dict[str, float]:
    """Compute all competition metrics for a single 3D case."""
    pred_regs = extract_regions(pred_mask)
    gt_regs = extract_regions(gt_mask)

    out: Dict[str, float] = {}
    for reg in ("WT", "TC", "ET"):
        d = compute_dice(pred_regs[reg], gt_regs[reg])
        hd = compute_hd95_mm(pred_regs[reg], gt_regs[reg], spacing=spacing)
        out[f"dice_{reg.lower()}"] = d
        out[f"hd95_{reg.lower()}"] = hd

    out["dice_mean"] = float((out["dice_wt"] + out["dice_tc"] + out["dice_et"]) / 3.0)
    out.update(compute_lesion_metrics(pred_regs["WT"], gt_regs["WT"], spacing=spacing))
    return out


def aggregate_case_metrics(case_metrics: List[Dict[str, float]]) -> Dict[str, float]:
    """Average per-case metrics across a validation set (handling finite HD95 separately)."""
    if not case_metrics:
        return {}

    summary: Dict[str, float] = {}
    scalar_keys = [
        "dice_wt",
        "dice_tc",
        "dice_et",
        "dice_mean",
        "lesion_sensitivity",
        "lesion_sens_score_10",
        "fp_vol_cm3",
        "fp_score_10",
    ]
    for k in scalar_keys:
        summary[k] = float(np.mean([m[k] for m in case_metrics]))

    for reg in ("wt", "tc", "et"):
        key = f"hd95_{reg}"
        vals = [m[key] for m in case_metrics]
        finite_vals = [v for v in vals if np.isfinite(v)]
        summary[f"{key}_finite_mean"] = float(np.mean(finite_vals)) if finite_vals else float("inf")
        summary[f"{key}_inf_count"] = int(sum(1 for v in vals if not np.isfinite(v)))

    return summary
