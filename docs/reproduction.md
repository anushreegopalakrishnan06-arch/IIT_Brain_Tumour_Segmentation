# Reproducing the Round 2 pipeline

The commands below run from the repository root. The synthetic tests use no competition files. The MRI examples require authorised access to the data and a compatible checkpoint.

## Environment and tests

Use Python 3.10 or newer in an isolated environment. Install a CUDA-enabled PyTorch build compatible with the NVIDIA driver for GPU use. The CPU tests used Python 3.12.

```bash
python -m pip install -r requirements.txt
python -m pip install pytest
python -m pytest -q
```

The [pipeline test](../tests/test_pipeline.py) trains a small model on synthetic volumes, evaluates it, generates a NIfTI mask, verifies the archive and decodes the CSV back into a volume.

## Inference on a folder

Set `WEIGHTS` to a trusted `best_model.pt` file. It contains the model configuration. For a subset, use a separate directory with one folder per case and no full test manifest.

```text
example/
└── test_inputs/
    └── case_001/
        ├── case_001_t1.nii.gz
        ├── case_001_t1c.nii.gz
        ├── case_001_t2.nii.gz
        └── case_001_flair.nii.gz
```

All four sequences must be aligned on the competition grid of 240 × 240 × 155 voxels. The loader checks their geometry. It does not register or resample scans.

```bash
WEIGHTS=/private/best_model.pt
python -m src.infer --checkpoints "$WEIGHTS" --data-root example --folder-only --output-dir outputs/example
```

The predicted mask is written to `outputs/example/test_masks/case_001.nii.gz`. Inference uses CUDA when available and supports CPU execution.

## Training and validation protocol

This section documents a fresh reproduction of the completed experiment. It consumes GPU time. A saved checkpoint is sufficient for inference and export.

Set `DATA` to the directory containing `train/`, `test_inputs/`, `train_manifest.csv` and `test_case_ids.csv`. Each training case also contains its segmentation label. Use an empty output directory and one visible NVIDIA T4. The split uses seed 42.

```bash
export CUDA_VISIBLE_DEVICES=0
DATA=/private/participants
RUN=outputs/dynunet_regions_fold0
CONFIG=configs/dynunet_regions.yaml
python -m src.train --config "$CONFIG" --data-root "$DATA" --output-dir outputs --inspect-only
python -m src.train --config "$CONFIG" --data-root "$DATA" --output-dir outputs --stop-at 12
python -m src.train --config "$CONFIG" --data-root "$DATA" --output-dir outputs --resume --expect-epoch 12 --stop-at 20 --patience 3
python -m src.evaluate --checkpoint "$RUN/best_model.pt" --data-root "$DATA" --splits-csv outputs/splits.csv --output-dir "$RUN/eval"
```

The two training commands reproduce the original session boundary at epoch 12. The run finished at epoch 20. The configuration uses a 180-epoch cosine schedule with ten warmup epochs. The stopping flags preserve the learning rates used in the experiment. The training budget guard limits cumulative usage to 8.5 T4 hours.

The training loop selected the best checkpoint using validation without flips. Final evaluation averaged the original view and three single-axis flips with 50% sliding-window overlap. Aggregate and per-case metrics are stored in `eval/validation_summary.csv` and `eval/val_case_metrics.csv` under the run directory. GPU and library differences can affect a fresh training run.

## Full test set and Round 2 CSV

Use the same data root and either an authorised checkpoint or the checkpoint produced above. For a fresh training run, set `WEIGHTS="$RUN/best_model.pt"`.

```bash
DATA=/private/participants
DEST=outputs/submission
python -m src.infer --checkpoints "$WEIGHTS" --data-root "$DATA" --output-dir "$DEST"
python -m src.submission --data-root "$DATA" --zip "$DEST/predictions.zip"
python -m scripts.encode_submission "$DEST/predictions.zip" "$DATA/test_case_ids.csv" "$DEST/submission.csv"
```

The ZIP contains one top-level `<case_id>.nii.gz` file per test case. The encoder accepts either the verified ZIP or the `test_masks/` folder. It checks the 115 IDs, volume dimensions and integer labels before replacing the destination CSV.

The leaderboard file has columns `Id` and `Prediction` in manifest order. Each prediction contains alternating labels and run lengths, including background, in NumPy C order. Each row decodes to 8,928,000 voxels. The export commands write files locally and make no submission.
