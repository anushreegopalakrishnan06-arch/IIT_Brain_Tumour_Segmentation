# Pixels to Prognosis

Segment glioma in four co-registered 3D MRI scans with a randomly initialized residual DynUNet. The model predicts whole tumour (WT), tumour core (TC) and enhancing tumour (ET). The pipeline uses only the official competition files. It never downloads weights.

Keep run outputs, validation scores and reports in private storage. The [architecture diagram](report/cover.png) shows the model structure.

## Continue from epoch 20 on a Kaggle T4

[Open the CPU launcher in Colab](https://colab.research.google.com/github/anushreegopalakrishnan06-arch/IIT_Brain_Tumour_Segmentation/blob/main/notebooks/continue_from_epoch_20.ipynb)

This launcher is specific to the completed epoch 20 run. Use it only if no additional training has run since then. The same Kaggle account needs access to the Round 2 input. In CPU Colab, allow the notebook to read the existing `IIT` secret and run all cells once. Use the original Drive account with the verified `private_resume` folder and the recovery receipt.

The private Kaggle job uses one T4 for epochs 21–24. It checks the training state, prior GPU hours, configuration and regenerated split before continuing the same learning rate schedule. It validates each epoch and evaluates a new best checkpoint with flip averaging. A higher training-time validation score does not guarantee a better four-view score. Keep both models until the comparison is complete.

Keep `kaggle-continue-20.json`. Reopening this launcher checks the existing job and collects the output in `private_continue`. If a job fails, check the logs and account for any GPU time before attempting recovery. The launcher never submits predictions.

## Prepare private Kaggle attachments from the completed run

The [CPU upload helper](notebooks/prepare_kaggle_files.ipynb) is specific to the reviewed run. It checks the original Drive prediction receipt and hashes before creating a private dataset and a separate offline CPU review notebook. Use the original account with the Colab secret `IIT` enabled and run all cells once. It expects `prediction_export/dataset/` and `submission_review/` in the private Drive folder, including the reviewed `Glioma_Segmentation_Report.pdf` and `kaggle_submission.ipynb`. Recovery mode is on by default. Set `RECOVER_EXPANDED_ZIP = False` only for the first upload. Other runs should use the manual checklist below.

Keep `submission_status.json`. If `PROCESSING_DATASET` returned HTTP 403, open the updated notebook on CPU and run all in recovery mode. It checks the existing dataset directly. If private Version 1 contains exactly the expected eight supporting files and 115 expanded masks by name and size, it requests one additional version with all nine files inside a transport ZIP. It retains Version 1. Extraction behaviour can vary. The helper checks the new file list and hashes the downloaded predictions ZIP before reporting success.

At `READY_FOR_WRITEUP`, confirm the deadline and team, then attach the verified dataset and separate code notebook. At `DATASET_MISMATCH` or `CHECK_DATASET_ACCESS`, stop and inspect the file list. Never attach the helper itself. Nothing is published or submitted by this notebook.

### Audit a dataset that Kaggle unpacked

If Version 2 still reports `DATASET_MISMATCH`, use [the read-only audit](notebooks/audit_kaggle_masks.ipynb) in a private CPU Colab session with the same Drive and `IIT` access. It downloads both dataset versions, compares decompressed NIfTI hashes against the reviewed 115-case archive and records missing or changed IDs in `private/kaggle_mask_audit.json`. It tests the ZIP and supporting files separately. A complete folder of expanded masks alone does not pass the ZIP check. Review competition guidance before submitting. This audit makes no Kaggle changes.

## Code for the Kaggle writeup

Import [kaggle_submission.ipynb](notebooks/kaggle_submission.ipynb) into a clean Kaggle notebook. Keep the default `review` mode, CPU, no credentials and no attached inputs when creating the code artifact. The notebook writes and checks the embedded modules without launching any training or inference. Review notebook visibility and attachments before submitting.

For independent verification in a **private** copy, attach the official data, enable dependency installation and select one T4. Use `predict` with the submitted dataset to recreate the masks, or `reproduce` to train from scratch with the original epoch boundary. Regenerate this code artifact with `python -m scripts.build_submission_notebook`. Keep the training continuation, prediction job, Drive helpers and raw outputs private.

## Generate test predictions from the verified private backup

[Open the prediction notebook in Colab](https://colab.research.google.com/github/anushreegopalakrishnan06-arch/IIT_Brain_Tumour_Segmentation/blob/main/notebooks/predict_from_kaggle.ipynb) on **CPU** with the original Drive account and access to the `IIT` secret. This procedure applies to the verified Kaggle continuation below.

1. Choose **Runtime → Run all** once. This requests a separate private T4 job using the official competition input and the completed training notebook's private output. It checks the model and fold against the backup and runs the existing pipeline in inspection, evaluation and prediction modes. No optimizer steps run.
2. Follow the printed notebook link. The job evaluates 92 validation cases and predicts the 115 test cases with the same flip averaging. It checks the masks against the manifest and original geometry, enforces the one-hour inference limit before packaging, and generates a writeup and media.
3. Leave the CPU runtime connected. It checks Kaggle every two minutes for up to 75 minutes, records the last observed state in `prediction_status.json` and retrieves a completed export. If Colab disconnects or the wait expires, run the **same CPU notebook** again. Keep `kaggle-prediction.json` even after an error. The saved job is checked and the export is copied to `My Drive/PixelsToPrognosis_T4/private/prediction_export`. Review the writeup, media and `dataset` folder privately. No publication or competition submission is automated.

To reproduce the training schedule from scratch, use the supplied DynUNet configuration with `--stop-at 12` on the initial run, then `--resume --expect-epoch 12 --stop-at 20 --patience 3` with the same configuration, split, and output directory. The optimizer follows the configured 180-epoch schedule. The original interruption during epoch 13 consumed time but its partial updates were discarded. Stochastic augmentations and hardware can affect exact replication.

![DynUNet architecture](report/cover.png)

## Continue the interrupted epoch 12 run on Kaggle

### Retry after the verified Kaggle storage error

If the first job stopped at `marker.rename` with `Errno 18` before training, use the [Colab launcher](https://colab.research.google.com/github/anushreegopalakrishnan06-arch/IIT_Brain_Tumour_Segmentation/blob/main/notebooks/start_kaggle_from_drive.ipynb) on CPU. Keep the original receipt and the downloaded `download (1).txt` log together in the private Drive folder. Run all once. The launcher checks the saved job status, receipt and log digests, and the five checkpoint files. Enter `RETRY` only if no later training has run. The new private version reuses the original Kaggle dataset. Keep both receipts even if the request times out. Check Kaggle Logs for `Resumed from ... at epoch 13` and the first batch. Skip the manual setup below when using the launcher.

### Verify the saved retry output

[Open the results checker in Colab](https://colab.research.google.com/github/anushreegopalakrishnan06-arch/IIT_Brain_Tumour_Segmentation/blob/main/notebooks/check_kaggle_result.ipynb) on CPU. Allow access to the existing `IIT` secret and select **Runtime → Run all**. This checks the private notebook named in the Drive retry receipt. After Kaggle reports completion it verifies the original split, epochs, selected checkpoint, validation score and T4 records. It copies the model and training files into `My Drive/PixelsToPrognosis_T4/private/private_resume` and writes `verified_result.json` after checking the copies. Keep that folder private. This step does not start a trainer or submit predictions.

### Manual setup for a first launch

Use [the private restart notebook](notebooks/kaggle_resume.ipynb) **once** in a new private Kaggle session. This notebook is specific to the first, interrupted Colab run. Keep the original Drive files untouched.

1. In `My Drive/PixelsToPrognosis_T4/private/dynunet_regions_fold0`, get `last.pt`, `best_model.pt`, `epochs.csv` and `sessions.csv`. Get `training_progress.csv` from the parent `private` folder. A header-only session log is expected after a hard disconnect. Stop if either checkpoint is missing.
2. Put only those five files at the root of a **private** Kaggle dataset. Exclude scans, split tables, raw logs, credentials and any case-level data. Never attach this restart dataset or private notebook to a public writeup.
3. From the competition's Code tab open a new private notebook. Import `kaggle_resume.ipynb`, attach the official Pixels to Prognosis input and your private dataset, enable package installation and select T4. The trainer exposes only GPU 0. If Kaggle offers T4 ×2, the second device stays unused.
4. Verify that the first Colab session stopped by the UTC bound in the notebook and no training has run since. Run all once. Watch for **Resumed ... at epoch 13**. Never launch a parallel saved version. Download the entire `/kaggle/working/private_resume` output before ending the session. Keep it private.

The notebook rebuilds the data split locally and verifies its hash. It checks epoch 12, both checkpoints and the session logs before continuing. If the shutdown record is missing, it charges through the observed upper bound and preserves the original logs. Preserve the original preprocessing time from Drive separately. The learning rate still follows the original 180-epoch schedule. The restart stops at epoch 20, after three consecutive validations without an improved score (ET score breaks ties), or at 8.5 cumulative T4 hours, whichever occurs first.

This notebook ends after training. For evaluation and inference, rebuild the original split with `--inspect-only`, then restore the saved experiment files into `outputs/dynunet_regions_fold0` and the progress and preprocessing CSVs into `outputs`. Preserve any `recovered_*.csv` in the experiment folder. Follow the evaluation and inference steps below. Full test inference must finish within one hour. The packaging check rejects longer runs.

After source edits, run `python scripts/build_notebook.py`, `python -m scripts.build_kaggle_resume` and `python -m scripts.build_submission_notebook`.

## Start on Google Colab

1. Accept the [Pixels to Prognosis rules](https://www.kaggle.com/competitions/pixels-to-prognosis/rules) with your Kaggle account.
2. In [Colab](https://colab.research.google.com/), upload [the self-contained notebook](notebooks/colab_train_pipeline.ipynb). Select **Runtime → Change runtime type → T4 GPU**.
3. Create a Kaggle API token in Kaggle Settings. Save it in the Colab **Secrets** panel as `KAGGLE_API_TOKEN` with notebook access. Keep it out of code, outputs and Git. For a custom secret name, set `TOKEN_SECRET_NAME` in the first cell to the name only. Legacy username/key secrets are also supported.
4. For a fresh run leave `PRIOR_GPU_HOURS = None`. Run the cells in order. Authorize Drive for checkpoints. Check the official dataset README and available VM disk space before training. The notebook downloads only the competition files, checks the 457 training and 115 test cases and builds a fixed split.
5. Keep **MyDrive/PixelsToPrognosis_T4/private** through all sessions. After training, the last cells evaluate the best checkpoint, create plots, predict the test set and stage **MyDrive/PixelsToPrognosis_T4/export/dataset**. If this folder already exists, keep the old export separately before creating another one.

The notebook includes all Python modules and configurations. It also runs in Kaggle with the competition input attached and package installation enabled. The first GPU is selected. Kaggle temporary files may disappear after a session. Publish the code without retraining to avoid duplicate GPU hours. Run `python scripts/build_notebook.py` after editing source or configs.

## Training budget and recovery

Use **one T4** and one trainer. The competition limit is **9 T4 GPU-hours**. The default stop target is 8.5 hours across training sessions in the same output root. A monotonic timer checks between training batches and validation cases. The timer includes data loading, augmentation, checkpoint writes and in-training validation. Separate inspection/splitting and test inference have their own CSVs. An active operation can overrun a check. Monitor the actual runtime and keep a separate record, especially after disconnects.

- On a normal resume keep the same output root, configuration and split. Training restores `last.pt` at an epoch boundary. Work since the last completed epoch still counts toward the budget.
- The private `training_progress.csv` records elapsed time at startup and roughly once per minute between batches or validation cases. Its largest total is a lower bound. Include any time after the last entry when reconciling an interrupted session. Keep this file with the private run folder.
- If a hard crash left `.training-active`, confirm the old trainer has stopped. For a session with completed epochs, preview recovery with `python -m src.recover --run "$RUN" --stopped-by "$STOP_UTC"`. Use the first UTC timestamp when you verified the trainer had stopped, including the offset. Review the result before repeating with `--confirmed-stopped`. This preserves the raw logs, archives the marker and counts the interrupted session through the observed stop as an upper bound. Leave `PRIOR_GPU_HOURS = None` after successful recovery.
- If the session cannot be reconstructed, reconcile the logs manually. Use `PRIOR_GPU_HOURS` or `--prior-gpu-hours` to include all prior time, including unlogged work. Never assume a missing session took zero time.
- A new directory or another machine cannot see past sessions. Account for those hours too. Keep interrupted session records and cross-check all logs before submission. The budget guard cannot verify time outside the run directory.

## Command line reproduction

Use Python 3.10+ with a CUDA-enabled PyTorch build on the T4. CPU checks were run on Python 3.12, PyTorch 2.8.0 and MONAI 1.6.2. See [requirements.txt](requirements.txt) for dependencies.

```bash
git clone https://github.com/anushreegopalakrishnan06-arch/IIT_Brain_Tumour_Segmentation.git
cd IIT_Brain_Tumour_Segmentation
python -m pip install -r requirements.txt
export CUDA_VISIBLE_DEVICES=0
# With the official input already mounted, set DATA to its root instead.
DATA="$(python -c 'import kagglehub; print(kagglehub.competition_download("pixels-to-prognosis"))' | tail -1)"
RUN=outputs/dynunet_regions_fold0
python -m src.train --config configs/dynunet_regions.yaml --data-root "$DATA" --output-dir outputs --inspect-only
python -m src.train --config configs/dynunet_regions.yaml --data-root "$DATA" --output-dir outputs --stop-at 12
python -m src.train --config configs/dynunet_regions.yaml --data-root "$DATA" --output-dir outputs --resume --expect-epoch 12 --stop-at 20 --patience 3
python -m src.evaluate --checkpoint "$RUN/best_model.pt" --data-root "$DATA" --splits-csv outputs/splits.csv --output-dir "$RUN/eval"
python -m src.visualize --epochs-csv "$RUN/epochs.csv" --out-dir export/media
```

The input root contains `train/<case_id>/`, `test_inputs/<case_id>/`, `train_manifest.csv` and `test_case_ids.csv`. A nested `participants/` directory is supported. The loader stacks T1, T1c, T2 and FLAIR in that order. Training requires a segmentation mask per case. Folds stratify by ET presence and WT volume quartile with seed 42. Fold 0 is the validation set. The optional `--cache-dir` stores preprocessed volumes on private disk and needs substantial free space.

KaggleHub may extract a scan as a directory named like `sample_t1c.nii`. Leave this layout intact. The loader checks that each such directory contains exactly one matching NIfTI file, such as `brain_t1ce.nii`.

The default model uses two 96³ patches per case and accumulates gradients for two batches of one case each. Every completed epoch validates on the full fold without flips. Selection uses the highest local segmentation score with ET region score as the tie-breaker. Final evaluation and test inference average identity and three axis flips. The alternative SegResNet configuration is available for separate experiments. Keep the final model within the total budget.

## Inference and packaging

With downloaded trained weights, set `WEIGHTS` to the attached Dataset's `best_model.pt`. The checkpoint contains the model configuration. No training or split file is needed for inference.

```bash
WEIGHTS="$RUN/best_model.pt"
python -m src.infer --checkpoints "$WEIGHTS" --data-root "$DATA" --output-dir outputs/submission
python -m src.submission --data-root "$DATA" --zip outputs/submission/predictions.zip
# After your own training, evaluation and inference
python -m src.bundle --data-root "$DATA" --run "$RUN" --destination export/dataset
python -m src.writeup --run "$RUN" --dataset export/dataset --output export/writeup.md
```

For a smaller folder, put cases under `example/test_inputs/<case_id>/` and run the following command. It writes masks only.

```bash
python -m src.infer --checkpoints "$WEIGHTS" --data-root example --folder-only --output-dir outputs/example
```

All inputs must use the competition grid of 240 × 240 × 155. Masks use integer labels 0 background, 1 necrotic/non-enhancing core, 2 edema, 3 enhancing tumour. The archive verifier decodes each gzipped NIfTI, checks labels, shape, orientation and affine, and requires exactly one root-level entry per CSV ID. Packaging checks checkpoint and ZIP hashes against the run logs.

## Validation and reporting

For each case, each region earns `0.7 × Dice + 0.3 × (1 − min(HD95_mm, 100) / 100)`. Both empty gives one, one empty gives zero. WT, TC and ET contribute 20, 20 and 25 points. Lesion sensitivity and false-positive control each contribute 10. The remaining 15 points depend on the technical report. Our local implementation uses 26-connected WT components and the pooled 95th percentile of distances between 6-connected surfaces in millimetres. The grader's connectivity and percentile conventions are unspecified.

Read `eval/validation_summary.csv` for aggregate scores and `eval/val_case_metrics.csv` for private failure analysis. Report one-sided empty counts alongside finite HD95 means. Optional `--tune-postprocess` explores a validation proxy and does not modify the selected configuration. Keep `--save-val-preds` and [3D Slicer](docs/3D_SLICER_GUIDE.md) work private.

### Submission checklist

- Review the automatically generated `export/writeup.md` for the default DynUNet run, or complete the [writeup template](report/kaggle_writeup_template.md) for a custom model. Verify the aggregate failure analysis and runtimes against the original logs. Keep it within 2,000 words. Choose **Round 2 · Glioma Segmentation**.
- Attach the cover and training curves, the public Kaggle notebook, the public GitHub link and the Kaggle Dataset containing the eight files from `export/dataset/` and the technical report PDF. Review any recovered session records.
- Never attach raw scans, ground truth, data caches, split files, private overlays, credentials or the entire run directory. Clear notebook outputs before publication.
- Submit one writeup before the deadline. A saved draft does not count.

### Tests

```bash
python -m pip install pytest
python -m pytest -q
```

Tests cover both networks, short CPU training and reload, regional scoring, NIfTI and archive validation, budget accounting, packaging and notebook consistency. They consume no competition GPU time.
