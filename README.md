# Pixels to Prognosis — 3D Multi-Modality Glioma Segmentation

From-scratch 3D deep learning pipeline built with **MONAI + PyTorch** for segmenting glioma sub-regions (`1: Necrotic Core`, `2: Peritumoural Edema`, `3: Enhancing Tumour`) from co-registered 4-modality MRI scans (`T1, T1c, T2, FLAIR`).

Designed strictly under competition rules:
- **No external datasets** and **no pretrained weights** (all models trained from scratch).
- **Compute budget guard** (`max_gpu_hours: 8.5` default) keeping total final training strictly under the **9 T4 GPU-hour** ceiling, with full per-session & per-epoch CSV + TensorBoard tracking.
- **Region-based formulation** (`[WT, TC, ET]`) with deep supervision, 4-flip TTA, and connected-component false-positive control.

---

## Repository Structure

```text
Brain_Tumour_Segmentation/
├── configs/
│   ├── dynunet_regions.yaml     # Primary 3D Residual DynUNet config
│   └── segresnet_regions.yaml   # Lightweight 3D SegResNetDS ablation config
├── docs/
│   └── 3D_SLICER_GUIDE.md       # Guide for 3D qualitative inspection in 3D Slicer
├── notebooks/
│   └── colab_train_pipeline.ipynb  # End-to-end Google Colab training & submission notebook
├── report/
│   ├── kaggle_writeup_template.md  # <2,000-word Kaggle Writeup template
│   └── technical_report.tex        # LaTeX technical report template
├── src/
│   ├── data/
│   │   ├── dataset.py           # Case discovery & stratified k-fold splits
│   │   └── transforms.py        # Foreground crop, z-score norm, 3D augmentations
│   ├── losses/
│   │   └── segmentation_loss.py # Deep-supervision Dice + BCE / DiceCE losses
│   ├── metrics/
│   │   └── competition_metrics.py # Dice, HD95 (mm), lesion sensitivity, FP volume (cm³)
│   ├── models/
│   │   └── factory.py           # From-scratch DynUNet & SegResNet builders
│   ├── utils/
│   │   └── tracking.py          # CSV (epochs/sessions), TensorBoard, W&B, seed setup
│   ├── evaluate.py              # Validation metrics, failure cases & threshold tuning
│   ├── infer.py                 # Test-set sliding-window + TTA + predictions.zip builder
│   ├── postprocess.py           # Hierarchical [WT, TC, ET] & connected-component cleanup
│   ├── train.py                 # Training loop with AMP, PersistentDataset & budget guard
│   └── visualize.py             # Matplotlib training curves & multi-planar MRI overlays
└── requirements.txt
```

---

## 1. Environment Setup

Tested on Python 3.10+ with PyTorch >= 2.1 and CUDA (Google Colab T4 16 GB GPU):

```bash
git clone https://github.com/anushreegopalakrishnan06-arch/IIT_Brain_Tumour_Segmentation.git
cd IIT_Brain_Tumour_Segmentation
pip install -r requirements.txt
```

---

## 2. Dataset Download (Kaggle)

Download the competition data (requires authenticated Kaggle credentials):

```python
import kagglehub
data_root = kagglehub.competition_download("pixels-to-prognosis")
print("Dataset path:", data_root)
```

---

## 3. Reproduce Training

Inspect the dataset and generate the stratified 5-fold split (`outputs/splits.csv`):

```bash
python -m src.train --config configs/dynunet_regions.yaml --data-root "<DATA_ROOT>" --output-dir outputs --inspect-only
```

Train Fold 0 from scratch (supports `--resume` across Colab sessions while enforcing `max_gpu_hours`):

```bash
python -m src.train --config configs/dynunet_regions.yaml --data-root "<DATA_ROOT>" --output-dir outputs --resume
```

Outputs saved to `outputs/dynunet_regions_fold0/`:
- `best_model.pt` / `last.pt` — Model weights, config, and seed
- `epochs.csv` — Per-epoch train/val loss, WT/TC/ET Dice, HD95, lesion sensitivity, FP volume, timestamps, and cumulative GPU-hours
- `sessions.csv` — Per-session start/end UTC, GPU type, duration, and seed
- `tb/` — TensorBoard logs (`tensorboard --logdir outputs/dynunet_regions_fold0/tb`)

---

## 4. Evaluate Validation Split & Tune Post-Processing

```bash
python -m src.evaluate \
  --checkpoint outputs/dynunet_regions_fold0/best_model.pt \
  --data-root "<DATA_ROOT>" \
  --splits-csv outputs/splits.csv \
  --output-dir outputs/dynunet_regions_fold0/eval \
  --tune-postprocess \
  --save-val-preds
```

Generate training curves and MRI overlay figures:

```bash
python -m src.visualize \
  --epochs-csv outputs/dynunet_regions_fold0/epochs.csv \
  --out-dir outputs/plots
```

---

## 5. Run Inference on a Folder of Test Cases

Generate `<case_id>.nii.gz` masks (`240 x 240 x 155`, `uint8`, matching input affine/orientation) and flat `predictions.zip` verified against `test_case_ids.csv`:

```bash
python -m src.infer \
  --checkpoints outputs/dynunet_regions_fold0/best_model.pt \
  --data-root "<DATA_ROOT>" \
  --output-dir outputs/submission
```

The verified submission archive is written to `outputs/submission/predictions.zip`.
