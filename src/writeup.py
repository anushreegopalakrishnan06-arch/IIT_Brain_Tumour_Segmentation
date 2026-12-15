"""Draft a competition writeup from a verified run, keeping individual scans and IDs private."""

import argparse
import math
from pathlib import Path

import pandas as pd
import torch

from src.submission import file_digest


def failure_analysis(cases):
    """Separate empty enhancing masks from poor overlap and disconnected false positives."""
    gt = cases.gt_et_voxels > 0
    pred = cases.pred_et_voxels > 0
    missed = int((gt & ~pred).sum())
    extra = int((~gt & pred).sum())
    both = cases.loc[gt & pred, "dice_et"]
    disconnected = int((cases.fp_vol_cm3 > 0).sum())
    parts = [
        f"Of {gt.sum()} cases with enhancing tumour, {missed} had an empty ET prediction.",
        f"Of {(~gt).sum()} cases without enhancement, {extra} had a nonempty ET prediction.",
    ]
    if len(both):
        parts.append(f"Where both ET masks were present ({len(both)} cases), mean ET Dice "
                     f"was {both.mean():.4f}. This excludes the automatic perfect scores for two empty masks.")
    parts.append(f"Disconnected false-positive components occurred in {disconnected} of {len(cases)} cases. "
                 f"At least one whole-tumour lesion was missed in "
                 f"{((cases.num_gt_lesions > 0) & (cases.lesion_sensitivity < 1)).sum()} cases.")
    parts.append("Filtering small components can remove true satellite lesions as well as noise. "
                 "Comparing masks before and after filtering would help isolate its effect.")
    return " ".join(parts)


def draft(run: Path, dataset: Path) -> str:
    def row(name):
        return pd.read_csv(dataset / name).iloc[0]

    summary = row("validation_summary.csv")
    inference = row("inference.csv")
    sessions = pd.read_csv(dataset / "sessions.csv")
    epochs = pd.read_csv(dataset / "epochs.csv")
    cases = pd.read_csv(run / "eval/val_case_metrics.csv", dtype={"case_id": str}, keep_default_na=False)
    splits = pd.read_csv(run.parent / "splits.csv", dtype={"case_id": str}, keep_default_na=False)
    weights = dataset / "best_model.pt"
    if file_digest(weights) != summary.checkpoint_sha256 or summary.checkpoint_sha256 != inference.checkpoint_sha256:
        raise ValueError("Run evaluation and inference with the same selected model")
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    data, prep, model, train = (cfg[k] for k in ("data", "preprocessing", "model", "training"))
    if model["name"] != "dynunet" or model["target_mode"] != "regions":
        raise ValueError("Use the manual template for alternative architectures")
    ids = splits.loc[splits.fold == data["val_fold"], "case_id"]
    if sorted(ids) != sorted(cases.case_id) or not math.isclose(cases.score_85.mean(), summary.score_85):
        raise ValueError("Private validation records do not match the selected fold and summary")

    rows = []
    for r in ("wt", "tc", "et"):
        distance = summary[f"hd95_{r}_finite_mean"]
        hd = f"{distance:.2f}" if math.isfinite(distance) else "N/A"
        rows.append(f"| {r.upper()} | {summary[f'dice_{r}']:.4f} | {hd} | "
                    f"{int(summary[f'hd95_{r}_inf_count'])} | {summary[f'score_{r}']:.4f} |")

    session_rows = []
    interrupted = False
    for s in sessions.itertuples():
        completed = f"{s.start_epoch}–{s.end_epoch}" if s.end_epoch >= s.start_epoch else "none"
        bound = getattr(s, "timing", "") == "interrupted_upper_bound"
        interrupted |= bound
        qualifier = " (upper bound)" if bound else ""
        session_rows.append(f"| {s.gpu_name} | {s.start_utc} | {s.end_utc}{qualifier} | {completed} | {s.duration_sec:.2f} |")

    hours = sessions.cumulative_gpu_hours.max()
    if not math.isfinite(hours) or hours > 9:
        raise ValueError("Check the cumulative GPU time before drafting")
    if abs(hours * 3600 - sessions.duration_sec.sum()) > 1 or not set(epochs.session_id) <= set(sessions.session_id):
        raise ValueError("Reconcile interrupted or external GPU sessions before drafting the compute statement")

    timing_note = ("For interrupted runs we estimated the start from the elapsed-time log and counted "
                   "through the verified shutdown upper bound, including incomplete epochs."
                   if interrupted else "")
    window = " × ".join(map(str, cfg["inference"]["sw_roi_size"]))
    patch = " × ".join(map(str, prep["patch_size"]))
    views = "the original volume and three single-axis flips" if inference.tta else "the original volume"
    report = f"""# Pixels to Prognosis — Segmenting glioma with a residual 3D DynUNet

*Learning nested tumour regions from four MRI modalities on a single T4*

## Why predict regions?

Whole tumour (WT) includes edema, tumour core (TC) excludes edema, and enhancing tumour (ET) lies inside the core. Three overlapping sigmoid channels let us train directly on those regions. ET carries 25 of the 85 segmentation points, so we examine missed and spurious enhancement separately.

## Data and preprocessing

We used only the competition data. We stratified {len(splits)} cases by ET presence and WT volume quartile into {data['num_folds']} folds with seed {cfg['seed']}. Fold {data['val_fold']} held {len(cases)} validation cases, leaving {len(splits) - len(cases)} for training.

We stacked T1, T1c, T2 and FLAIR on the original aligned grid. We checked the shapes and affines and skipped resampling to preserve the native boundaries. Cropping to the nonzero bounding box with a four-voxel margin removed empty space. We standardized nonzero intensities separately for each channel to reduce differences in scanner scale.

Each training case supplied {prep['samples_per_volume']} patches of {patch} voxels. The positive and negative sampling weights were {prep['pos_sample_weight']:g} and {prep['neg_sample_weight']:g}. This emphasizes tumour tissue while retaining examples of normal anatomy. Augmentation included flips, rotations, scaling, intensity shifts, contrast changes, noise and smoothing.

## Architecture and training

We initialized every weight from scratch. The 3D residual DynUNet used channel widths {', '.join(map(str, model['filters']))}. Volumetric convolutions capture context across slices. Skip connections preserve spatial detail for the decoder.

We combined batch Dice with binary cross-entropy, using deep supervision weights {', '.join(map(str, cfg['loss']['ds_weights']))}. Dice rewards overlap on small regions while cross-entropy supervises individual voxels. We used AdamW with a scheduled peak learning rate of {train['lr']:g}, weight decay {train['weight_decay']:g}, {train['warmup_epochs']} warmup epochs and cosine decay over the remainder of a planned {train['epochs']} epochs. Each batch contained {train['batch_size']} case(s) and we accumulated gradients over {train['grad_accum_steps']} batches before clipping at norm {train['grad_clip_norm']:g}.

We completed {len(epochs)} epochs and selected epoch {checkpoint['epoch']} by validation segmentation score, with ET region score breaking ties. Each region combines 70% Dice and 30% normalized HD95. The local estimate includes lesion sensitivity and false-positive control. Reusing the validation fold for checkpoint selection may make this estimate optimistic.

## Inference

Test inference used {views} with Gaussian-weighted {window} windows and {cfg['inference']['sw_overlap']:.0%} overlap. WT, TC and ET thresholds were {inference.wt_thresh:g}, {inference.tc_thresh:g} and {inference.et_thresh:g}. We removed WT components below {int(inference.min_wt_cc_voxels)} voxels and suppressed ET when its total volume was below {int(inference.min_et_voxels)} voxels. We constrained core and enhancement to WT and included retained enhancement in TC. We restored each mask to the input grid and checked its labels and affine.

## Validation and error analysis

| Region | Dice | Finite mean HD95 (mm) | One-sided empty cases | Mean region score |
|---|---|---|---|---|
{chr(10).join(rows)}

Mean lesion sensitivity was {summary.lesion_sensitivity:.4f} and mean unmatched false-positive volume was {summary.fp_vol_cm3:.3f} cm³. The local validation estimate was {summary.score_85:.3f} out of 85. One-sided empty regions contribute zero to the region score and are excluded from the finite distance mean. When both masks are empty, Dice is one and distance is zero.

{failure_analysis(cases)}

## Compute

Input checks and split creation took {row('preprocessing.csv').inspection_and_split_sec:.2f} seconds. Session durations include online preprocessing and in-training validation. {timing_note}

| GPU | Start UTC | End UTC | Completed epochs | Seconds |
|---|---|---|---|---|
{chr(10).join(session_rows)}

Total training time was {"at most " if interrupted else ""}{hours:.5f} T4 GPU-hours. Test inference on {inference.device} took {inference.duration_sec:.2f} seconds for {int(inference.cases)} cases, excluding archive packaging.
"""
    if len(report.split()) > 2000:
        raise ValueError("Shorten the session table to stay within 2,000 words")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = draft(args.run, args.dataset)
    args.output.write_text(report, encoding="utf-8")
    print(f"Review the {len(report.split())}-word draft and session records before submission.")


if __name__ == "__main__":
    main()
