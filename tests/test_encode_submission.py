"""Check the exact label order, case identity and failure behaviour of Round 2 export."""

import csv
import zipfile

import nibabel as nib
import numpy as np
import pytest

from scripts.encode_submission import encode_mask, encode_submission
from src.data import dataset


def test_c_order_including_background(monkeypatch):
    monkeypatch.setattr(dataset, "VOLUME_SHAPE", (2, 2, 3))
    mask = np.array([0, 0, 1, 1, 1, 2, 3, 3, 3, 3, 0, 0], dtype=np.uint8).reshape(2, 2, 3)
    assert encode_mask(np.asfortranarray(mask)) == "0 2 1 3 2 1 3 4 0 2"
    assert encode_mask(np.zeros_like(mask)) == "0 12"
    with pytest.raises(ValueError, match="shape"):
        encode_mask(mask[0])
    for bad in (mask.astype(float), np.full_like(mask, 4), np.full(mask.shape, -1)):
        with pytest.raises(ValueError, match="integer"):
            encode_mask(bad)


def test_zip_matches_folder_and_invalid_output_is_never_published(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset, "VOLUME_SHAPE", (2, 2, 3))
    monkeypatch.setattr(dataset, "TEST_COUNT", 2)
    manifest = tmp_path / "ids.csv"
    manifest.write_text("Id\n002\n001\n")
    archive = tmp_path / "predictions.zip"
    out = tmp_path / "submission.csv"
    with zipfile.ZipFile(archive, "w") as z:
        for i in (1, 2):
            mask = np.full(dataset.VOLUME_SHAPE, i, np.uint8)
            path = tmp_path / f"{i:03d}.nii.gz"
            nib.save(nib.Nifti1Image(mask, np.eye(4)), path)
            z.write(path, path.name)
    for source in (archive, tmp_path):
        encode_submission(source, manifest, out)
        assert list(csv.reader(out.read_text().splitlines())) == [
            ["Id", "Prediction"], ["002", "2 12"], ["001", "1 12"]
        ]
    previous = out.read_bytes()
    nib.save(nib.Nifti1Image(mask + 4, np.eye(4)), tmp_path / "001.nii.gz")
    with pytest.raises(ValueError, match="integer"):
        encode_submission(tmp_path, manifest, out)
    assert out.read_bytes() == previous
    for ids in ("001\n", "001\n001\n", "001\n003\n"):
        manifest.write_text("Id\n" + ids)
        with pytest.raises(ValueError):
            encode_submission(archive, manifest, out)
    assert out.read_bytes() == previous
