"""Competition constraints that must hold even on malformed inputs."""

import csv
import gzip
import zipfile

import nibabel as nib
import numpy as np
import pytest

from src import submission
from src.data import dataset
from src.metrics.competition_metrics import evaluate_case
from src.utils.budget import BudgetReached, TrainingBudget


def test_case_ids(tmp_path):
    manifest = tmp_path / "test_case_ids.csv"
    for bad in ("001\n001", "../case", "folder/id", " ", "foo\\id"):
        manifest.write_text("case_id\n" + bad)
        with pytest.raises(ValueError):
            dataset._extract_case_ids_from_csv(manifest)
    assert dataset._match_modality("case-T2-FLAIR.nii.gz") == "flair"
    assert dataset._match_modality("case-T1_CE.nii.gz") == "t1c"


def test_kagglehub_nested_modalities(tmp_path):
    expected = []
    for outer, inner in zip(("t1n", "t1c", "t2w", "t2f"), ("t1", "t1ce", "t2", "flair")):
        folder = tmp_path / f"sample_{outer}.nii"
        folder.mkdir()
        path = folder / f"brain_{inner}.nii"
        path.touch()
        expected.append(str(path))
    assert dataset.resolve_case_files(tmp_path, require_label=False)["image"] == expected
    (tmp_path / "sample_seg.nii").touch()
    assert dataset.resolve_case_files(tmp_path)["image"] == expected
    wrong = folder / "brain_t1.nii"
    wrong.touch()
    with pytest.raises(ValueError, match="one matching flair"):
        dataset.resolve_case_files(tmp_path)
    path.unlink()
    with pytest.raises(ValueError, match="one matching flair"):
        dataset.resolve_case_files(tmp_path)


def test_empty_and_physical_metrics():
    gt = np.zeros((10, 10, 10), dtype=np.uint8)
    pred = gt.copy()
    gt[1, 1, 1] = gt[8, 8, 8] = 1
    pred[1, 1, 1] = 3
    pred[8, 8, 7] = 2
    result = evaluate_case(pred, gt, (1., 2., 3.))
    assert result["dice_wt"] == result["lesion_sensitivity"] == 0.5
    assert result["hd95_wt"] == 3
    assert result["fp_vol_cm3"] == pytest.approx(0.006)
    assert result["fp_score_10"] == pytest.approx(9.994)
    assert result["dice_et"] == 0 and np.isinf(result["hd95_et"])
    perfect = evaluate_case(gt, gt)
    assert perfect["dice_et"] == 1 and perfect["hd95_et"] == 0


@pytest.mark.parametrize("problem", ["affine", "shape", "labels", "float", "corrupt", "nested", "duplicate", "missing"])
def test_reject_invalid_archives(tmp_path, monkeypatch, problem):
    shape = (4, 4, 4)
    monkeypatch.setattr(submission, "VOLUME_SHAPE", shape)
    monkeypatch.setattr(dataset, "VOLUME_SHAPE", shape)
    source = tmp_path / "ref.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros(shape, np.uint8), np.eye(4)), source)
    records = [{"case_id": "001", "image": [str(source)] * 4}]
    arr = np.zeros((4, 4, 3) if problem == "shape" else shape,
                   np.float32 if problem == "float" else np.uint8)
    if problem == "labels":
        arr[0] = 4
    affine = np.eye(4)
    if problem == "affine":
        affine[1, 3] = 2
    raw = gzip.compress(nib.Nifti1Image(arr, affine).to_bytes())
    archive = tmp_path / "predictions.zip"
    with zipfile.ZipFile(archive, "w") as f:
        if problem != "missing":
            f.writestr("dir/001.nii.gz" if problem == "nested" else "001.nii.gz",
                       b"broken" if problem == "corrupt" else raw)
        if problem == "duplicate":
            with pytest.warns(UserWarning):
                f.writestr("001.nii.gz", raw)
    with pytest.raises(ValueError):
        submission.verify_submission_zip(archive, records)


def test_budget_persists_interrupted_time(tmp_path, monkeypatch):
    clock = [100.]
    monkeypatch.setattr("src.utils.budget.time.monotonic", lambda: clock[0])
    session = tmp_path / "fold0"
    session.mkdir()
    with (session / "sessions.csv").open("w") as f:
        csv.writer(f).writerows([["duration_sec", "cumulative_gpu_hours", "gpu_name"],
                                 [14400, 4, "Tesla T4"], [7200, 6, "Tesla T4"]])
    budget = TrainingBudget(tmp_path, 8.5, "Tesla T4")
    budget.start()
    assert budget.hours() == 6
    clock[0] += 2.5 * 3600
    with pytest.raises(BudgetReached):
        budget.check()
    with pytest.raises(RuntimeError):
        TrainingBudget(tmp_path, 8.5, "Tesla T4")
    with pytest.raises(BudgetReached):
        TrainingBudget(tmp_path, 8.5, "Tesla T4", 8.6).start()
    budget.finish()
    with pytest.raises(ValueError):
        TrainingBudget(tmp_path, 9.1, "Tesla T4")
    with pytest.raises(ValueError):
        TrainingBudget(tmp_path, 8.5, "Tesla P100")


def test_progress_survives_a_lost_runtime(tmp_path, monkeypatch):
    clock = [0.]
    monkeypatch.setattr("src.utils.budget.time.monotonic", lambda: clock[0])
    first = TrainingBudget(tmp_path, 8.5, "Tesla T4", 2)
    competing = TrainingBudget(tmp_path, 8.5, "Tesla T4")
    first.start()
    with pytest.raises(FileExistsError):
        competing.start()
    clock[0] += 15
    first.check()
    clock[0] += 50
    first.check()
    with first.progress.open() as stream:
        assert len(list(csv.DictReader(stream))) == 2
    with pytest.raises(RuntimeError):
        TrainingBudget(tmp_path, 8.5, "Tesla T4")
    resumed = TrainingBudget(tmp_path, 8.5, "Tesla T4", 1)
    assert resumed.prior == pytest.approx(2 + 65 / 3600)
    assert TrainingBudget(tmp_path, 8.5, "Tesla T4", 2.1).prior == 2.1


def test_official_scoring_is_per_case():
    from src.metrics.competition_metrics import aggregate_case_metrics, hd_score

    assert hd_score(25) == .75 and hd_score(120) == hd_score(float("inf")) == 0
    gt = np.zeros((8, 8, 8), dtype=np.uint8)
    gt[1, 1, 1] = 3
    pred = gt.copy()
    perfect = evaluate_case(pred, gt)
    assert perfect["score_85"] == 85
    pred[1, 1, 1] = 1
    missed = evaluate_case(pred, gt)
    assert missed["score_85"] == 60 and missed["score_et"] == 0
    assert aggregate_case_metrics([perfect, missed])["score_85"] == 72.5
    pred[:] = 0
    pred[2, 1, 1] = 3
    shifted = evaluate_case(pred, gt, (25., 1., 1.))
    assert shifted["score_et"] == pytest.approx(.3 * .75)
    assert shifted["score_85"] == pytest.approx(65 * .3 * .75 + 9.975)


def test_full_size_nifti_geometry(tmp_path):
    shape = (240, 240, 155)
    affine = np.diag([-1., -1., 1., 1.])
    affine[:3, 3] = [112., 87., -77.]
    image = nib.Nifti1Image(np.zeros(shape, np.uint8), affine)
    ref = tmp_path / "scan.nii.gz"
    nib.save(image, ref)
    records = [{"case_id": "00001", "image": [str(ref)] * 4}]
    archive = tmp_path / "predictions.zip"
    with zipfile.ZipFile(archive, "w") as f:
        f.writestr("00001.nii.gz", gzip.compress(image.to_bytes()))
    submission.verify_submission_zip(archive, records)
