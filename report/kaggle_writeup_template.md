# [Title: From-Scratch 3D Region-Based DynUNet for Multi-Modality Glioma Segmentation]
**Subtitle:** *Directly Optimizing Nested Tumour Regions and False-Positive Control Under a 9 T4 GPU-Hour Budget*

> **Note:** Keep total word count strictly **under 2,000 words**. Select **Round 2: Glioma Segmentation** track before submitting, and attach a **cover image** in the Media Gallery.

---

## 1. Thought Process & Problem Framing
- **Clinical & Metric Alignment:** Glioma sub-regions are nested (`WT = 1+2+3`, `TC = 1+3`, `ET = 3`), and the evaluation rubric weights Enhancing Tumour (`ET`, 25 pts + tie-breaker) highest alongside boundary accuracy (`HD95`), lesion-wise sensitivity (10 pts), and false-positive volume control (10 pts).
- **Key Design Decision — Region-Based Prediction vs. 4-Class Softmax:** Instead of predicting 4 mutually exclusive softmax classes, we reformulated the output into 3 overlapping sigmoid channels `[WT, TC, ET]`. This gives `ET` and `TC` dedicated gradient signals and lets us enforce anatomical hierarchy (`WT ⊇ TC ⊇ ET`) during post-processing.
- **Compute Budget Allocation:** Under the strict **9 T4 GPU-hour** ceiling for the final model (and zero external data / zero pretrained weights), we prioritized patch-based 3D convolutions with mixed precision (`AMP`), disk-cached deterministic preprocessing (`PersistentDataset`), and foreground cropping to maximize useful gradient updates per GPU-hour.

## 2. Preprocessing & Augmentation Pipeline
- **Modality Stacking:** Co-registered 3D scans stacked in canonical order `[T1, T1c, T2, FLAIR]` (`4 x 240 x 240 x 155`), preserving native orientation and voxel spacing.
- **Foreground Cropping:** Cropped tightly to the non-zero brain bounding box (`margin=4` voxels) to eliminate empty air background, reducing memory and speeding up both training patches and sliding-window inference while pasting predictions back into exact `(240, 240, 155)` coordinates with original NIfTI affines/headers.
- **Intensity Normalization:** Channel-wise z-score normalization computed strictly over non-zero brain voxels (`NormalizeIntensityd(nonzero=True, channel_wise=True)`) to standardize arbitrary MRI scanner scales.
- **3D Data Augmentations:** Balanced foreground/background `128x128x128` patch sampling (`2:1` positive-to-negative ratio), random 3-axis flips (`p=0.5`), random 3D affine rotation/scaling (`p=0.25`), channel-wise intensity scaling/shifting, mild Gaussian noise/smoothing, and gamma contrast adjustment to prevent overfitting on 457 cases.

## 3. Model Architecture
- **Selected Architecture:** 3D Residual `DynUNet` (nnU-Net-style topology) built in MONAI from random initialization (`filters = [32, 64, 128, 256, 320]`, Instance Normalization, LeakyReLU, 5 resolution stages with deep supervision at 3 scales).
- **Why DynUNet over heavier Transformers (e.g., UNETR/SwinUNETR):** On ~365 training cases from scratch without pretraining and under a 9 T4 GPU-hour budget, inductive biases in 3D convolutions with instance normalization converge faster and generalize better than data-hungry Vision Transformers. We also benchmarked 3D `SegResNetDS` as a lightweight ablation.

## 4. Training Strategy & Reproducibility
- **Loss Function:** Sum of batch-wise `DiceLoss(sigmoid=True)` + `BCEWithLogitsLoss` with deep supervision weights `[1.0, 0.5, 0.25]` (`batch=True` stabilizes gradients when patches lack `ET`).
- **Optimizer & Schedule:** `AdamW` (`lr = 3e-4`, `weight_decay = 1e-4`), 10-epoch linear warmup + cosine annealing, gradient clipping (`norm = 1.0`), FP16 AMP, effective batch size 4 (`batch_size=2`, `grad_accum=2`).
- **Validation Split:** Stratified 5-fold CV stratified jointly by Enhancing Tumour presence (`has_et`) and Whole Tumour volume quartile (`seed = 42`).
- **Inference & Post-Processing:** Gaussian-weighted sliding-window inference (`128x128x128`, `overlap=0.5`) with 4-flip Test-Time Augmentation, followed by 26-connected-component filtering (`min_wt_cc_voxels`) to suppress false-positive volume and minimum `ET` volume thresholding (`min_et_voxels`) to avoid catastrophic empty-`ET` false positives.

## 5. Validation Results & Failure Analysis
*(Replace placeholders below with your actual logged metrics from `val_case_metrics.csv` and `epochs.csv`)*

| Model / Experiment | WT Dice | TC Dice | ET Dice | WT HD95 (mm) | ET HD95 (mm) | Lesion Sens. | FP Vol (cm³) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SegResNetDS (Baseline) | `0.XXX` | `0.XXX` | `0.XXX` | `X.XX` | `X.XX` | `0.XXX` | `X.XX` |
| DynUNet (Region + DS) | `0.XXX` | `0.XXX` | `0.XXX` | `X.XX` | `X.XX` | `0.XXX` | `X.XX` |
| DynUNet + TTA + Postproc | `0.XXX` | `0.XXX` | `0.XXX` | `X.XX` | `X.XX` | `0.XXX` | `X.XX` |

- **Honest Failure Analysis:** *(Inspect the worst 5 cases printed by `src/evaluate.py` and visually inspect them in 3D Slicer / Matplotlib)*:
  1. Small or absent enhancing core cases (e.g., low-grade gliomas where faint T1c hyperintensity triggers false-positive `ET`).
  2. Multifocal satellite lesions below the connected-component filter size threshold (trade-off between lesion sensitivity and FP volume).
  3. Diffuse edema boundaries on FLAIR contributing to elevated `WT HD95`.

## 6. Compute Accounting
*(Fill directly from `outputs/<exp>/sessions.csv` and `epochs.csv`)*
- **Hardware:** Google Colab NVIDIA Tesla T4 (16 GB VRAM)
- **Preprocessing & Disk Cache Time:** `XX min` (one-time)
- **Training Sessions:** Session 1: `X.XX hrs` (epochs 1–XX); Session 2: `X.XX hrs` (epochs XX–XX) — **Total Final Model Training: `X.XX` T4 GPU-hours** (strictly `< 9.0` hours)
- **Inference Time (115 test cases):** `XX min`
- **Random Seed:** `42`
