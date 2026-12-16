# Pixels to Prognosis · 3D glioma segmentation

This project segments gliomas in brain MRI for [Pixels to Prognosis Round 2](https://www.kaggle.com/competitions/pixels-to-prognosis-round-2). A residual 3D DynUNet uses four aligned MRI sequences to identify the whole tumour, tumour core and enhancing tumour.

The model produced **115 segmentation masks for 115 test cases**. Kaggle accepted and scored the Round 2 submission. Re-encoding the saved masks reproduced the submitted CSV byte for byte.

![Residual 3D DynUNet architecture for glioma segmentation](report/cover.png)

## Data and model

| Dataset split | Cases | Purpose |
| --- | ---: | --- |
| Training | 365 | Learn tumour boundaries from labelled MRI volumes |
| Validation | 92 | Select the model checkpoint and evaluate segmentation quality |
| Test | 115 | Generate one mask per case for Kaggle |

The project used only the official competition data. The [data loader](src/data/dataset.py) divided the 457 labelled cases into five folds, balancing the presence of enhancing tumour and whole-tumour volume quartiles. Fold 0 was the validation set.

1. **Preprocessing.** The pipeline checked the alignment of T1, contrast-enhanced T1, T2 and FLAIR scans. It cropped the foreground with a four-voxel margin and standardised nonzero intensities separately for each sequence.
2. **Training.** The [PyTorch and MONAI model](src/models) trained from scratch for 20 epochs on an NVIDIA T4. Training used 96 × 96 × 96 voxel patches, AdamW, mixed precision and a combination of Dice loss and binary cross-entropy with deep supervision.
3. **Model selection.** Validation after each epoch ranked checkpoints by the local competition score, with enhancing-tumour performance as the tie-breaker. The final model used the epoch 19 checkpoint.
4. **Inference.** [Sliding-window inference](src/infer.py) blended overlapping patches with Gaussian weights and averaged four views of each scan. The pipeline restored each mask to the original 240 × 240 × 155 grid, preserving its orientation and voxel spacing.

## Reading a segmentation mask

Each mask stores one integer per voxel. Healthy brain tissue and empty space both have label 0. To see the surrounding anatomy, overlay the mask on the corresponding MRI as shown in the [3D Slicer guide](docs/3D_SLICER_GUIDE.md).

| Label | Tissue | Evaluation regions |
| ---: | --- | --- |
| 0 | Background, including healthy tissue | None |
| 1 | Necrotic or non-enhancing tumour core | Whole tumour, tumour core |
| 2 | Peritumoural oedema | Whole tumour |
| 3 | Enhancing tumour | Whole tumour, tumour core, enhancing tumour |

[Post-processing](src/postprocess.py) enforced these nested regions. It removed whole-tumour components smaller than 150 voxels and suppressed enhancing tumour when its total volume was below 50 voxels in a case. These filters can also remove small true lesions.

## Evaluation and export

The [validation metrics](src/metrics/competition_metrics.py) combined Dice overlap (70%) and a normalised 95th-percentile Hausdorff distance (30%) for each region. Lesion sensitivity measured how often the model detected separate tumours. False-positive volume measured predictions disconnected from any true lesion.

The [archive verifier](src/submission.py) checked case IDs, image geometry and labels for every NIfTI mask. The [Round 2 encoder](scripts/encode_submission.py) converted the masks into one row per case in `submission.csv`. An [end-to-end test](tests/test_pipeline.py) decodes the exported labels and compares every voxel with the saved mask.

## Reproducibility

The [reproduction guide](docs/reproduction.md) covers the environment, inference with authorised weights, training, evaluation and CSV export. The [model configuration](configs/dynunet_regions.yaml) records the architecture, optimiser and thresholds.

The current source tree excludes MRI scans, trained weights, case-level predictions and the technical report. This research model has not been validated for clinical use.
