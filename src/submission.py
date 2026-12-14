"""Validate the actual compressed predictions against the original MRI headers."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np

from src.data.dataset import TEST_COUNT, VOLUME_SHAPE, check_geometry, discover_test_cases


def file_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def submission_cases(root: str | Path):
    records = discover_test_cases(root, require_manifest=True)
    if len(records) != TEST_COUNT:
        raise ValueError(f"Expected {TEST_COUNT} test IDs, found {len(records)}")
    return records


def verify_submission_zip(zip_path: Path, records: list[dict]) -> None:
    expected = {r["case_id"] + ".nii.gz": r for r in records}
    if len(expected) != len(records) or not records:
        raise ValueError("Expected unique test IDs")
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != set(expected):
            raise ValueError("ZIP must contain exactly one top-level .nii.gz file per test ID")
        for name, record in expected.items():
            ref = check_geometry(record)
            try:
                raw = gzip.decompress(archive.read(name))
                mask = nib.Nifti1Image.from_bytes(raw)
                if mask.shape != VOLUME_SHAPE or not np.allclose(
                    mask.affine, ref.affine, atol=1e-5, rtol=0
                ) or nib.aff2axcodes(mask.affine) != nib.aff2axcodes(ref.affine):
                    raise ValueError("Shape, orientation or affine differs from input")
                if mask.get_data_dtype().kind not in "iu":
                    raise ValueError("Expected integer storage")
                if not np.isin(np.asarray(mask.dataobj), [0, 1, 2, 3]).all():
                    raise ValueError("Expected labels 0 through 3")
            except Exception as exc:
                raise ValueError(f"Invalid prediction {name} ({exc})") from exc
    print(f"Verified {len(records)} masks against the input scans.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--zip", required=True, type=Path)
    args = parser.parse_args()
    verify_submission_zip(args.zip, submission_cases(args.data_root))


if __name__ == "__main__":
    main()
