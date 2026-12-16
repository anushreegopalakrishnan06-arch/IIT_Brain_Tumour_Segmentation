"""Exercise the actual entry points using only transient, small array fixtures."""

import sys
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from scripts import encode_submission
from src import writeup, bundle, evaluate, infer, submission, train
from src.data import dataset
from src.data.transforms import get_base_preprocess_transforms, load_and_preprocess_for_inference
from src.losses.segmentation_loss import build_loss
from src.models.factory import build_model


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    shape = (32, 32, 32)
    monkeypatch.setattr(dataset, "TRAIN_COUNT", 4)
    monkeypatch.setattr(dataset, "TEST_COUNT", 1)
    monkeypatch.setattr(submission, "TEST_COUNT", 1)
    monkeypatch.setattr(submission, "VOLUME_SHAPE", shape)
    monkeypatch.setattr(dataset, "VOLUME_SHAPE", shape)
    root = tmp_path / "participants"
    affine = np.diag([-1., 2., 1., 1.])
    rng = np.random.default_rng(42)
    for i in range(5):
        folder = root / ("train" if i < 4 else "test_inputs") / f"00{i}"
        folder.mkdir(parents=True)
        for suffix in ("t1n", "t1c", "t2w", "t2f"):
            arr = np.zeros(shape, np.float32)
            arr[6:26, 6:26, 6:26] = rng.standard_normal((20, 20, 20))
            nib.save(nib.Nifti1Image(arr, affine), folder / f"00{i}-{suffix}.nii.gz")
        if i < 4:
            label = np.zeros(shape, np.uint8)
            label[10:22, 10:22, 10:22] = 2
            label[12:20, 12:20, 12:20] = 1
            label[14:18, 14:18, 14:18] = 3
            nib.save(nib.Nifti1Image(label, affine), folder / "seg.nii.gz")
    (root / "test_case_ids.csv").write_text("case_id\n004\n")
    (root / "train_manifest.csv").write_text("case_id\n000\n001\n002\n003\n")
    return tmp_path


@pytest.mark.parametrize("name", ["dynunet", "segresnet"])
def test_deep_supervision(name):
    cfg = yaml.safe_load(Path(f"configs/{name}_regions.yaml").read_text())
    model = build_model(cfg)
    loss = build_loss(cfg)(model(torch.randn(1, 4, 32, 32, 32)), torch.zeros(1, 3, 32, 32, 32))
    loss.backward()
    assert torch.isfinite(loss) and any(p.grad is not None for p in model.parameters())


def test_preprocessing(inputs):
    record = dataset.discover_train_cases(inputs)[0]
    x, shape, bbox, _ = load_and_preprocess_for_inference(record["image"])
    y = get_base_preprocess_transforms()(record)
    assert shape == (32, 32, 32) and bbox == (slice(2, 30),) * 3
    torch.testing.assert_close(x[0], y["image"], atol=1e-5, rtol=1e-5)
    assert y["label"].sum((1, 2, 3)).tolist() == [12**3, 8**3, 4**3]


def run_cli(monkeypatch, module, *args):
    monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, args)])
    module.main()


def test_pipeline(inputs, monkeypatch):
    cfg = yaml.safe_load(Path("configs/dynunet_regions.yaml").read_text())
    cfg["model"]["filters"] = [4, 8, 16, 32]
    cfg["training"]["epochs"] = 2
    cfg["data"].update(num_workers=0, num_folds=2)
    cfg["preprocessing"]["patch_size"] = [32] * 3
    cfg["inference"]["sw_roi_size"] = [32] * 3
    config = inputs / "tiny.yaml"
    config.write_text(yaml.safe_dump(cfg))
    out = inputs / "out"
    exp = out / cfg["experiment_name"]
    args = ["--data-root", inputs, "--output-dir", out, "--config", config, "--cache-dir", inputs / "cache"]
    run_cli(monkeypatch, train, *args, "--inspect-only")
    run_cli(monkeypatch, train, *args)
    run_cli(monkeypatch, train, *args, "--resume")
    logs = pd.read_csv(exp / "epochs.csv")
    assert logs.epoch.tolist() == [1, 2] and logs.val_loss.notna().all()
    assert pd.read_csv(exp / "sessions.csv").cumulative_gpu_hours.tolist() == [0]
    model = exp / "best_model.pt"
    run_cli(monkeypatch, evaluate, "--data-root", inputs, "--output-dir", exp / "eval",
            "--checkpoint", model, "--splits-csv", out / "splits.csv", "--tune-postprocess")
    run_cli(monkeypatch, infer, "--data-root", inputs, "--output-dir", out / "submission",
            "--checkpoints", model)
    archive = out / "submission" / "predictions.zip"
    run_cli(monkeypatch, submission, "--data-root", inputs, "--zip", archive)
    with zipfile.ZipFile(archive) as z:
        assert z.namelist() == ["004.nii.gz"]

    leaderboard = archive.with_name("submission.csv")
    run_cli(monkeypatch, encode_submission, archive, inputs / "participants/test_case_ids.csv", leaderboard)
    row = pd.read_csv(leaderboard, dtype=str).iloc[0]
    assert row.Id == "004"
    pairs = np.fromstring(row.Prediction, sep=" ", dtype=int).reshape(-1, 2)
    decoded = np.repeat(pairs[:, 0], pairs[:, 1]).reshape(dataset.VOLUME_SHAPE)
    saved = nib.load(archive.parent / "test_masks/004.nii.gz")
    np.testing.assert_array_equal(decoded, np.asarray(saved.dataobj))

    # Real CPU sessions must be rejected. Exercise the T4 branch with isolated test metadata.
    destination = inputs / "dataset"
    with pytest.raises(ValueError, match="T4"):
        bundle.stage(inputs, exp, destination)
    sessions = pd.read_csv(exp / "sessions.csv")
    sessions["gpu_name"] = "Test T4"
    sessions.to_csv(exp / "sessions.csv", index=False)
    bundle.stage(inputs, exp, destination)
    assert {p.name for p in destination.iterdir()} == {
        "best_model.pt", "epochs.csv", "sessions.csv", "configuration.csv",
        "preprocessing.csv", "inference.csv", "predictions.zip", "validation_summary.csv"
    }
    # Reconcile the fixture's short synthetic session for the report generator.
    staged = pd.read_csv(destination / "sessions.csv")
    staged["cumulative_gpu_hours"] = staged.duration_sec.cumsum() / 3600
    staged.to_csv(destination / "sessions.csv", index=False)
    report = writeup.draft(exp, destination)
    assert "2 validation cases" in report and "We completed 2 epochs" in report
    assert "Test T4" in report and len(report.split()) < 2000
    assert "case_id" not in report and ".nii.gz" not in report
    # Exercise export and disclosure when a T4 VM never closed its session log.
    sessions.iloc[:0].to_csv(exp / "sessions.csv", index=False)
    staged["timing"] = "interrupted_upper_bound"
    staged.to_csv(exp / "recovered_fixture.csv", index=False)
    recovered = inputs / "recovered"
    bundle.stage(inputs, exp, recovered)
    assert "Total training time was at most" in writeup.draft(exp, recovered)
    staged["cumulative_gpu_hours"] += 1
    staged.to_csv(destination / "sessions.csv", index=False)
    with pytest.raises(ValueError, match="Reconcile"):
        writeup.draft(exp, destination)
    with pytest.raises(ValueError, match="empty dataset"):
        bundle.stage(inputs, exp, destination)
    timing = out / "submission" / "inference.csv"
    raw = timing.read_bytes()
    pd.read_csv(timing).assign(duration_sec=3600.1).to_csv(timing, index=False)
    with pytest.raises(ValueError, match="one hour"):
        bundle.stage(inputs, exp, inputs / "too_slow")
    timing.write_bytes(raw)
    with archive.open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        bundle.stage(inputs, exp, inputs / "new")


def test_short_resume_preserves_schedule_and_stops(inputs, monkeypatch):
    cfg = yaml.safe_load(Path("configs/dynunet_regions.yaml").read_text())
    cfg["model"]["filters"] = [4, 8, 16, 32]
    cfg["data"].update(num_workers=0, num_folds=2)
    cfg["preprocessing"]["patch_size"] = [32] * 3
    cfg["inference"]["sw_roi_size"] = [32] * 3
    config = inputs / "resume.yaml"
    config.write_text(yaml.safe_dump(cfg))
    out = inputs / "private"
    exp = out / cfg["experiment_name"]
    args = ["--data-root", inputs, "--output-dir", out, "--config", config]
    resume = ["--resume", "--expect-epoch", 1, "--patience", 3]
    with pytest.raises(FileNotFoundError, match="Refusing"):
        run_cli(monkeypatch, train, *args, *resume)
    original = train.validate_epoch

    def fixed_validation(*params):
        return dict(original(*params), score_85=50., score_et=10.)

    monkeypatch.setattr(train, "validate_epoch", fixed_validation)
    run_cli(monkeypatch, train, *args, "--stop-at", 1)
    with pytest.raises(ValueError, match="Unexpected resume"):
        run_cli(monkeypatch, train, *args, "--resume", "--expect-epoch", 2)
    run_cli(monkeypatch, train, *args, *resume, "--stop-at", 20)
    ckpt = torch.load(exp / "last.pt", map_location="cpu", weights_only=True)
    assert ckpt["epoch"] == 4 and ckpt["config"]["training"]["epochs"] == 180
    assert pd.read_csv(exp / "epochs.csv").epoch.tolist() == [1, 2, 3, 4]
    run_cli(monkeypatch, train, *args, "--resume", "--expect-epoch", 4, "--patience", 3)
    assert len(pd.read_csv(exp / "sessions.csv")) == 2
