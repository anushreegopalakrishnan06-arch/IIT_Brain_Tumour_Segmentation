"""Region-based and multi-class 3D segmentation losses with deep supervision."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.losses import DiceCELoss, DiceLoss


class RegionDiceBCELoss(nn.Module):
    """Combined batch-wise Dice + BCE loss for overlapping sigmoid regions [WT, TC, ET]."""

    def __init__(self, dice_weight: float = 1.0, bce_weight: float = 1.0):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.dice = DiceLoss(
            sigmoid=True,
            squared_pred=False,
            batch=True,
            smooth_nr=1e-5,
            smooth_dr=1e-5,
        )
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.dice_weight * self.dice(logits, target) + self.bce_weight * self.bce(
            logits, target
        )


class DeepSupervisionWrapper(nn.Module):
    """Apply a base segmentation loss across main and deep-supervision heads.

    Supports:
      - single Tensor: (B, C, H, W, D)
      - DynUNet 6D Tensor: (B, K, C, H, W, D)
      - SegResNetDS list/tuple of Tensors at possibly different spatial resolutions
    """

    def __init__(self, base_loss: nn.Module, weights: Sequence[float] = (1.0, 0.5, 0.25)):
        super().__init__()
        self.base_loss = base_loss
        self.weights = list(weights)

    def forward(self, preds, target: torch.Tensor) -> torch.Tensor:
        if isinstance(preds, torch.Tensor):
            if preds.ndim == 6:
                # DynUNet deep supervision output: (B, K, C, H, W, D)
                heads = list(torch.unbind(preds, dim=1))
            else:
                return self.base_loss(preds, target)
        elif isinstance(preds, (list, tuple)):
            heads = list(preds)
        else:
            raise TypeError(f"Unsupported prediction type: {type(preds)}")

        weights = self.weights[: len(heads)]
        if len(weights) < len(heads):
            weights = weights + [weights[-1] * 0.5] * (len(heads) - len(weights))
        norm = sum(weights)

        total_loss = 0.0
        for w, head in zip(weights, heads):
            if head.shape[2:] != target.shape[2:]:
                # Downsample ground truth to match auxiliary head resolution
                tgt = F.interpolate(target.float(), size=head.shape[2:], mode="nearest")
                if target.dtype in (torch.int64, torch.int32, torch.uint8):
                    tgt = tgt.to(target.dtype)
            else:
                tgt = target
            total_loss = total_loss + (w / norm) * self.base_loss(head, tgt)
        return total_loss


def build_loss(cfg: dict) -> nn.Module:
    """Build loss function from config."""
    target_mode = cfg["model"].get("target_mode", "regions")
    lcfg = cfg.get("loss", {})
    dice_w = float(lcfg.get("dice_weight", 1.0))
    ce_w = float(lcfg.get("ce_weight", 1.0))
    ds_weights = lcfg.get("ds_weights", [1.0, 0.5, 0.25])

    if target_mode == "regions":
        base = RegionDiceBCELoss(dice_weight=dice_w, bce_weight=ce_w)
    else:
        base = DiceCELoss(
            to_onehot_y=True,
            softmax=True,
            batch=True,
            lambda_dice=dice_w,
            lambda_ce=ce_w,
        )
    return DeepSupervisionWrapper(base, weights=ds_weights)
