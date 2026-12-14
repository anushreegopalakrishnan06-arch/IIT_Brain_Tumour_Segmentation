"""Post-processing to convert model probabilities into anatomically consistent masks."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def remove_small_components(mask: np.ndarray, min_voxels: int) -> np.ndarray:
    """Remove 26-connected components smaller than min_voxels."""
    if min_voxels <= 0 or not np.any(mask):
        return mask
    conn = np.ones((3, 3, 3), dtype=np.int32)
    labeled, num = ndimage.label(mask, structure=conn)
    if num == 0:
        return mask
    counts = np.bincount(labeled.ravel())
    keep = counts >= min_voxels
    keep[0] = False
    return keep[labeled]


def probs_to_labels(
    probs: np.ndarray,
    target_mode: str = "regions",
    wt_thresh: float = 0.50,
    tc_thresh: float = 0.50,
    et_thresh: float = 0.50,
    min_wt_cc_voxels: int = 150,
    min_et_voxels: int = 50,
) -> np.ndarray:
    """Convert probability tensor (C, H, W, D) to discrete uint8 mask {0, 1, 2, 3}.

    Enforces:
      - Connected-component filtering on Whole Tumour (reduces false-positive volume)
      - Minimum total ET volume threshold (reduces catastrophic empty-ET false positives)
      - Hierarchical consistency WT >= TC >= ET
    """
    if target_mode == "regions":
        wt = probs[0] >= wt_thresh
        wt = remove_small_components(wt, min_wt_cc_voxels)

        tc = (probs[1] >= tc_thresh) & wt
        et = (probs[2] >= et_thresh) & wt

        if 0 < int(np.sum(et)) < min_et_voxels:
            et[:] = False

        # Hierarchical consistency: ET is part of TC
        tc = tc | et

        out = np.zeros(wt.shape, dtype=np.uint8)
        out[wt] = 2
        out[tc] = 1
        out[et] = 3
        return out

    # Multiclass softmax probabilities (4, H, W, D) -> classes 0, 1, 2, 3
    raw = np.argmax(probs, axis=0).astype(np.uint8)
    wt = remove_small_components(raw > 0, min_wt_cc_voxels)
    raw[~wt] = 0
    if 0 < int(np.sum(raw == 3)) < min_et_voxels:
        raw[raw == 3] = 1
    return raw
