"""Matplotlib visualization tools for training curves, GT vs prediction overlays, and cover image."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from src.data.dataset import resolve_case_files
from src.cover import draw_cover

# Distinct colors for labels: 0=transparent, 1=Necrotic (red), 2=Edema (gold), 3=Enhancing (cyan)
LABEL_CMAP = ListedColormap(["none", "#ef4444", "#facc15", "#06b6d4"])


def plot_training_curves(epochs_csvs: List[Path], labels: List[str], out_path: Path) -> None:
    """Plot training loss, validation loss, and WT/TC/ET Dice curves across experiments."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), dpi=160)

    for csv_path, name in zip(epochs_csvs, labels):
        df = pd.read_csv(csv_path)
        axes[0].plot(df["epoch"], df["train_loss"], label=f"{name} (train)", linewidth=1.8)
        val_df = df.dropna(subset=["val_loss"])
        if not val_df.empty:
            axes[0].plot(val_df["epoch"], val_df["val_loss"], "--", label=f"{name} (val)", linewidth=1.6)
            axes[1].plot(val_df["epoch"], val_df["val_dice_mean"], marker="o", markersize=3, label=name)

            if len(epochs_csvs) == 1:
                axes[2].plot(val_df["epoch"], val_df["val_dice_wt"], label="WT (1+2+3)", linewidth=2.0)
                axes[2].plot(val_df["epoch"], val_df["val_dice_tc"], label="TC (1+3)", linewidth=2.0)
                axes[2].plot(val_df["epoch"], val_df["val_dice_et"], label="ET (3)", linewidth=2.0)
            else:
                axes[2].plot(val_df["epoch"], val_df["val_dice_et"], label=f"{name} ET", linewidth=1.8)

    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Dice + BCE Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Mean Validation Dice")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice")
    axes[1].set_ylim(0, 1)
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    axes[2].set_title("Region Validation Dice (WT / TC / ET)" if len(epochs_csvs) == 1 else "Enhancing Tumour (ET) Dice")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Dice")
    axes[2].set_ylim(0, 1)
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved training curves to {out_path}")


def _norm_slice(slc: np.ndarray) -> np.ndarray:
    nz = slc[slc > 0]
    if nz.size == 0:
        return np.zeros_like(slc, dtype=np.float32)
    p1, p99 = np.percentile(nz, [1, 99])
    clipped = np.clip(slc, p1, p99)
    return (clipped - p1) / max(1e-6, p99 - p1)


def plot_case_comparison(
    case_dir: Path,
    pred_path: Path,
    out_path: Path,
    title: Optional[str] = None,
) -> None:
    """Plot T1c, FLAIR, Ground Truth overlay, and Prediction overlay across 3 orthogonal planes."""
    files = resolve_case_files(case_dir, require_label=True)
    t1c = np.asarray(nib.load(files["image"][1]).dataobj, dtype=np.float32)
    flair = np.asarray(nib.load(files["image"][3]).dataobj, dtype=np.float32)
    gt = np.asarray(nib.load(files["label"]).dataobj, dtype=np.uint8)
    pred = np.asarray(nib.load(str(pred_path)).dataobj, dtype=np.uint8)

    # Pick slices centered on tumour centroid
    fg = np.argwhere(gt > 0)
    if fg.size > 0:
        cx, cy, cz = np.round(fg.mean(axis=0)).astype(int)
    else:
        cx, cy, cz = [s // 2 for s in gt.shape]

    planes = [
        ("Axial", lambda v: np.rot90(v[:, :, cz])),
        ("Coronal", lambda v: np.rot90(v[:, cy, :])),
        ("Sagittal", lambda v: np.rot90(v[cx, :, :])),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(14, 10.5), dpi=160, facecolor="#0f172a")
    col_titles = ["T1c (Contrast)", "FLAIR (Edema)", "Ground Truth", "Model Prediction"]

    for r, (plane_name, slicer) in enumerate(planes):
        t1c_s = _norm_slice(slicer(t1c))
        fl_s = _norm_slice(slicer(flair))
        gt_s = slicer(gt)
        pr_s = slicer(pred)

        views = [
            (t1c_s, None),
            (fl_s, None),
            (t1c_s, gt_s),
            (t1c_s, pr_s),
        ]
        for c, (bg, mask) in enumerate(views):
            ax = axes[r, c]
            ax.imshow(bg, cmap="gray")
            if mask is not None:
                masked = np.ma.masked_where(mask == 0, mask)
                ax.imshow(masked, cmap=LABEL_CMAP, vmin=0, vmax=3, alpha=0.65, interpolation="nearest")
            ax.axis("off")
            if r == 0:
                ax.set_title(col_titles[c], color="white", fontsize=11, fontweight="bold")
            if c == 0:
                ax.text(
                    0.03,
                    0.92,
                    plane_name,
                    transform=ax.transAxes,
                    color="#38bdf8",
                    fontsize=10,
                    fontweight="bold",
                )

    patches = [
        mpatches.Patch(color="#ef4444", label="1: Necrotic Core"),
        mpatches.Patch(color="#facc15", label="2: Peritumoural Edema"),
        mpatches.Patch(color="#06b6d4", label="3: Enhancing Tumour"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=3, frameon=False, labelcolor="white", fontsize=10)
    fig.suptitle(title or f"3D Glioma Segmentation — {case_dir.name}", color="white", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved case comparison to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Matplotlib plots for report and media gallery.")
    parser.add_argument("--epochs-csv", nargs="+", type=Path, help="One or more epochs.csv files")
    parser.add_argument("--exp-names", nargs="+", type=str, default=None, help="Labels for each csv")
    parser.add_argument("--case-dir", type=Path, default=None, help="Path to a training/val case folder")
    parser.add_argument("--pred-nii", type=Path, default=None, help="Path to predicted .nii.gz for case-dir")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/plots"))
    args = parser.parse_args()

    if args.epochs_csv:
        names = args.exp_names or [p.parent.name for p in args.epochs_csv]
        plot_training_curves(args.epochs_csv, names, args.out_dir / "training_curves.png")
        draw_cover(args.out_dir / "cover.png")

    if args.case_dir and args.pred_nii:
        plot_case_comparison(
            args.case_dir,
            args.pred_nii,
            args.out_dir / f"case_{args.case_dir.name}_comparison.png",
        )


if __name__ == "__main__":
    main()
