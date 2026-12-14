"""MONAI 3D preprocessing, region conversion, and data augmentation transforms."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from monai.transforms import (
    Compose,
    CropForegroundd,
    DeleteItemsd,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    MapTransform,
    NormalizeIntensityd,
    RandAdjustContrastd,
    RandAffined,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandScaleIntensityd,
    RandShiftIntensityd,
    SpatialPadd,
)


class ConvertToBraTSRegionsd(MapTransform):
    """Convert discrete labels {0, 1, 2, 3} into 3 nested binary channels [WT, TC, ET].

    WT (Whole Tumour): labels 1, 2, 3
    TC (Tumour Core):  labels 1, 3
    ET (Enhancing):    label 3
    """

    def __call__(self, data):
        d = dict(data)
        for key in self.key_iterator(d):
            label = d[key]
            if label.ndim == 4 and label.shape[0] == 1:
                label = label[0]
            wt = (label == 1) | (label == 2) | (label == 3)
            tc = (label == 1) | (label == 3)
            et = label == 3
            if isinstance(label, torch.Tensor):
                stacked = torch.stack([wt, tc, et], dim=0).float()
            else:
                stacked = np.stack([wt, tc, et], axis=0).astype(np.float32)
            d[key] = stacked
        return d


class AddForegroundMaskd(MapTransform):
    """Create a temporary binary mask (1 where any label > 0) for positive-patch sampling."""

    def __init__(self, keys=("label",), out_key="fg_mask"):
        super().__init__(keys)
        self.out_key = out_key

    def __call__(self, data):
        d = dict(data)
        lbl = d[self.keys[0]]
        if isinstance(lbl, torch.Tensor):
            d[self.out_key] = (lbl > 0).any(dim=0, keepdim=True).float()
        else:
            d[self.out_key] = (lbl > 0).any(axis=0, keepdims=True).astype(np.float32)
        return d


def get_base_preprocess_transforms(
    target_mode: str = "regions",
    crop_foreground: bool = True,
    normalize_nonzero: bool = True,
    is_train_or_val: bool = True,
) -> Compose:
    """Deterministic preprocessing pipeline (safe to cache to disk with PersistentDataset).

    Note: Native scan orientation is preserved (no reorientation) so all spatial
    coordinates and affines match the competition NIfTI specification.
    """
    img_keys = ["image"]
    all_keys = ["image", "label"] if is_train_or_val else ["image"]

    transforms = [
        LoadImaged(keys=all_keys, image_only=True),
        EnsureChannelFirstd(keys=all_keys),
    ]

    if crop_foreground:
        transforms.append(
            CropForegroundd(
                keys=all_keys,
                source_key="image",
                select_fn=lambda x: x != 0,
                allow_smaller=True,
                margin=4,
            )
        )

    transforms.append(
        NormalizeIntensityd(keys=img_keys, nonzero=normalize_nonzero, channel_wise=True)
    )

    if is_train_or_val and target_mode == "regions":
        transforms.append(ConvertToBraTSRegionsd(keys=["label"]))

    transforms.append(EnsureTyped(keys=all_keys, track_meta=False))
    return Compose(transforms)


def get_train_aug_transforms(
    patch_size: Sequence[int] = (128, 128, 128),
    samples_per_volume: int = 2,
    pos_weight: float = 2.0,
    neg_weight: float = 1.0,
    target_mode: str = "regions",
) -> Compose:
    """Stochastic 3D patch sampling and MRI data augmentations applied per epoch."""
    patch_size = tuple(int(x) for x in patch_size)
    all_keys = ["image", "label"]

    transforms = [
        SpatialPadd(keys=all_keys, spatial_size=patch_size),
    ]

    if target_mode == "regions":
        transforms.extend(
            [
                AddForegroundMaskd(keys=["label"], out_key="fg_mask"),
                RandCropByPosNegLabeld(
                    keys=all_keys,
                    label_key="fg_mask",
                    spatial_size=patch_size,
                    pos=pos_weight,
                    neg=neg_weight,
                    num_samples=samples_per_volume,
                    image_key="image",
                    image_threshold=0,
                ),
                DeleteItemsd(keys=["fg_mask"]),
            ]
        )
    else:
        transforms.append(
            RandCropByPosNegLabeld(
                keys=all_keys,
                label_key="label",
                spatial_size=patch_size,
                pos=pos_weight,
                neg=neg_weight,
                num_samples=samples_per_volume,
                image_key="image",
                image_threshold=0,
            )
        )

    transforms.extend(
        [
            RandFlipd(keys=all_keys, prob=0.5, spatial_axis=0),
            RandFlipd(keys=all_keys, prob=0.5, spatial_axis=1),
            RandFlipd(keys=all_keys, prob=0.5, spatial_axis=2),
            RandAffined(
                keys=all_keys,
                prob=0.25,
                rotate_range=(0.2, 0.2, 0.2),
                scale_range=(0.1, 0.1, 0.1),
                mode=("bilinear", "nearest"),
                padding_mode="border",
            ),
            RandScaleIntensityd(keys=["image"], factors=0.15, prob=0.3, channel_wise=True),
            RandShiftIntensityd(keys=["image"], offsets=0.15, prob=0.3, channel_wise=True),
            RandGaussianNoised(keys=["image"], prob=0.15, mean=0.0, std=0.05),
            RandGaussianSmoothd(
                keys=["image"],
                sigma_x=(0.5, 1.0),
                sigma_y=(0.5, 1.0),
                sigma_z=(0.5, 1.0),
                prob=0.15,
            ),
            RandAdjustContrastd(keys=["image"], gamma=(0.7, 1.5), prob=0.15),
            EnsureTyped(keys=all_keys, dtype=(torch.float32, torch.float32), track_meta=False),
        ]
    )
    return Compose(transforms)


def get_val_transforms(
    target_mode: str = "regions",
    crop_foreground: bool = True,
    normalize_nonzero: bool = True,
) -> Compose:
    """Validation pipeline returning normalized volumes and discrete/region labels."""
    return get_base_preprocess_transforms(
        target_mode=target_mode,
        crop_foreground=crop_foreground,
        normalize_nonzero=normalize_nonzero,
        is_train_or_val=True,
    )


def load_and_preprocess_for_inference(
    image_paths: Sequence[str],
    crop_foreground: bool = True,
    normalize_nonzero: bool = True,
    margin: int = 4,
):
    """Load 4 NIfTI modalities directly, record foreground bbox, and z-score normalize.

    Returns:
        norm_vol: torch.FloatTensor of shape (1, 4, H', W', D')
        orig_shape: tuple (H, W, D)
        bbox: tuple (sl_h, sl_w, sl_d) to paste predictions back into (H, W, D)
        ref_img: nibabel Nifti1Image from first modality (for affine & header zooms)
    """
    import nibabel as nib

    vols = []
    ref_img = None
    for idx, p in enumerate(image_paths):
        nii = nib.load(p)
        if idx == 0:
            ref_img = nii
        arr = np.asarray(nii.dataobj, dtype=np.float32)
        vols.append(arr)

    stacked = np.stack(vols, axis=0)  # (4, H, W, D)
    orig_shape = stacked.shape[1:]

    fg_mask = np.any(stacked != 0, axis=0)
    if crop_foreground and np.any(fg_mask):
        coords = np.argwhere(fg_mask)
        mins = np.maximum(coords.min(axis=0) - margin, 0)
        maxs = np.minimum(coords.max(axis=0) + margin + 1, np.array(orig_shape))
        bbox = (
            slice(int(mins[0]), int(maxs[0])),
            slice(int(mins[1]), int(maxs[1])),
            slice(int(mins[2]), int(maxs[2])),
        )
    else:
        bbox = (slice(0, orig_shape[0]), slice(0, orig_shape[1]), slice(0, orig_shape[2]))

    cropped = stacked[:, bbox[0], bbox[1], bbox[2]].copy()

    # Channel-wise z-score normalization on non-zero voxels
    for c in range(cropped.shape[0]):
        ch = cropped[c]
        mask = ch != 0 if normalize_nonzero else np.ones_like(ch, dtype=bool)
        if np.any(mask):
            vals = ch[mask]
            mean = float(vals.mean())
            std = float(vals.std())
            std = std if std > 1e-6 else 1.0
            ch[mask] = (vals - mean) / std
            if normalize_nonzero:
                ch[~mask] = 0.0
        cropped[c] = ch

    tensor = torch.from_numpy(cropped).unsqueeze(0).float()  # (1, 4, H', W', D')
    return tensor, orig_shape, bbox, ref_img
