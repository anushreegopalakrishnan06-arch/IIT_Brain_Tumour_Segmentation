"""Encode Round 2 NIfTI predictions as Id,Prediction rows in manifest order."""

import argparse
import csv
import gzip
import tempfile
import zipfile
from contextlib import nullcontext
from pathlib import Path

import nibabel as nib
import numpy as np

from src.data import dataset


def encode_mask(mask: np.ndarray) -> str:
    """Write label-length pairs, including background, without reorienting the image."""
    if mask.shape != dataset.VOLUME_SHAPE:
        raise ValueError(f"Expected shape {dataset.VOLUME_SHAPE}, got {mask.shape}")
    if mask.dtype.kind not in "iu" or mask.min() < 0 or mask.max() > 3:
        raise ValueError("Expected integer labels 0 through 3")
    flat = mask.ravel(order="C")
    edges = np.r_[0, np.flatnonzero(flat[1:] != flat[:-1]) + 1, flat.size]
    values = flat[edges[:-1]]
    lengths = np.diff(edges)
    return " ".join(f"{int(v)} {n}" for v, n in zip(values, lengths))


def encode_submission(source: Path, manifest: Path, output: Path) -> None:
    ids = dataset._extract_case_ids_from_csv(manifest)
    if len(ids) != dataset.TEST_COUNT:
        raise ValueError(f"Expected {dataset.TEST_COUNT} test IDs, found {len(ids)}")
    if output.suffix.lower() != ".csv" or output.resolve() in {manifest.resolve(), source.resolve()}:
        raise ValueError("Choose a separate CSV output file")
    output.parent.mkdir(parents=True, exist_ok=True)
    reader = nullcontext(None) if source.is_dir() else zipfile.ZipFile(source)
    with reader as archive:
        names = archive.namelist() if archive else [p.name for p in source.glob("*.nii.gz")]
        if len(names) != len(ids) or set(names) != {f"{cid}.nii.gz" for cid in ids}:
            raise ValueError("Expected exactly one top-level .nii.gz mask per test ID")
        # A bad final mask must never leave an apparently complete submission file.
        with tempfile.TemporaryDirectory(dir=output.parent) as temp:
            partial = Path(temp) / "submission.csv"
            with partial.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(["Id", "Prediction"])
                for cid in ids:
                    name = f"{cid}.nii.gz"
                    if archive:
                        img = nib.Nifti1Image.from_bytes(gzip.decompress(archive.read(name)))
                    else:
                        img = nib.load(source / name)
                    writer.writerow([cid, encode_mask(np.asanyarray(img.dataobj))])
            partial.replace(output)
    print(f"Encoded {len(ids)} cases in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Verified predictions.zip or test_masks directory")
    parser.add_argument("manifest", type=Path, help="Official test_case_ids.csv")
    parser.add_argument("output", type=Path, help="Destination submission.csv")
    args = parser.parse_args()
    encode_submission(args.source, args.manifest, args.output)


if __name__ == "__main__":
    main()
