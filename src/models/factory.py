"""3D segmentation architectures trained strictly from scratch (no pretrained weights)."""

from __future__ import annotations

from typing import Any, Dict

import torch.nn as nn
from monai.networks.nets import DynUNet, SegResNet, SegResNetDS


def build_model(cfg: Dict[str, Any]) -> nn.Module:
    """Instantiate a 3D segmentation network with random initialization from scratch."""
    mcfg = cfg["model"]
    name = mcfg["name"].lower()
    in_channels = int(mcfg.get("in_channels", 4))
    target_mode = mcfg.get("target_mode", "regions")
    out_channels = 3 if target_mode == "regions" else 4
    deep_supervision = bool(mcfg.get("deep_supervision", True))
    dropout = float(mcfg.get("dropout", 0.0))

    if name == "dynunet":
        filters = list(mcfg.get("filters", [32, 64, 128, 256, 320]))
        num_stages = len(filters)
        kernels = [[3, 3, 3]] * num_stages
        strides = [[1, 1, 1]] + [[2, 2, 2]] * (num_stages - 1)
        upsample_kernels = [[2, 2, 2]] * (num_stages - 1)
        return DynUNet(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernels,
            strides=strides,
            upsample_kernel_size=upsample_kernels,
            filters=filters,
            dropout=dropout if dropout > 0 else None,
            norm_name=("INSTANCE", {"affine": True}),
            act_name=("leakyrelu", {"inplace": True, "negative_slope": 0.01}),
            deep_supervision=deep_supervision,
            deep_supr_num=2 if deep_supervision else 1,
            res_block=True,
        )

    if name == "segresnet":
        init_filters = int(mcfg.get("init_filters", 32))
        blocks_down = tuple(mcfg.get("blocks_down", [1, 2, 2, 4]))
        blocks_up = tuple(mcfg.get("blocks_up", [1, 1, 1]))
        if deep_supervision:
            return SegResNetDS(
                spatial_dims=3,
                in_channels=in_channels,
                out_channels=out_channels,
                init_filters=init_filters,
                blocks_down=blocks_down,
                blocks_up=blocks_up,
                dsdepth=3,
                norm="INSTANCE",
                act="LEAKYRELU",
            )
        return SegResNet(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=out_channels,
            init_filters=init_filters,
            blocks_down=blocks_down,
            blocks_up=blocks_up,
            dropout_prob=dropout,
            norm=("INSTANCE", {"affine": True}),
        )

    raise ValueError(f"Unknown model name '{name}'. Supported: 'dynunet', 'segresnet'.")
