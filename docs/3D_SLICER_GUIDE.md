# 3D Slicer Visualization Guide (Ground Truth vs Predicted Tumour Masks)

Use **3D Slicer** (free, open-source: <https://www.slicer.org/>) to inspect 3D multi-planar overlays and surface meshes for qualitative verification and failure analysis in your Technical Report.

## 1. Load MRI Volumes & Masks
1. Download a validation case's 4 MRI modalities (`T1`, `T1c`, `T2`, `FLAIR`), its ground-truth mask, and your model's predicted `<case_id>.nii.gz` from `outputs/<exp>/val_preds/`.
2. Open **3D Slicer** -> click **Add Data** (`Ctrl+O`).
3. Load `T1c` and `FLAIR` normally as **Volume**.
4. For the ground-truth mask and predicted mask (`<case_id>.nii.gz`):
   - Click **Show Options** in the Add Data dialog.
   - Set **Description** to **Segmentation** (or **LabelMap**).
   - Click **OK**.

## 2. Configure Label Colors & Names
In the **Segmentations** module:
- Label `1` — **Necrotic / Non-Enhancing Core** (Red `#EF4444`)
- Label `2` — **Peritumoural Edema** (Yellow `#FACC15`)
- Label `3` — **Enhancing Tumour** (Cyan `#06B6D4`)

## 3. Generate 3D Surface Comparison
1. Select the **Segmentations** module -> click **Create** next to **Closed surface** representation.
2. In the **Data** module, toggle visibility between Ground Truth and Prediction segmentations, or set Prediction to **2D Outline** and Ground Truth to **2D Fill (50% opacity)** to spot boundary errors (high HD95) and small false-positive islands.
3. Capture screenshots from the **Red (Axial)**, **Yellow (Sagittal)**, **Green (Coronal)**, and **3D** views using **Screen Capture** module for your Kaggle Writeup Media Gallery.
