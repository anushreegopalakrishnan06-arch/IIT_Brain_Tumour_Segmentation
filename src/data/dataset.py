"""Dataset discovery and stratified k-fold split generation for Pixels to Prognosis."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

VOLUME_SHAPE = (240, 240, 155)
TRAIN_COUNT = 457
TEST_COUNT = 115

# Match complete modality tokens so that T2-FLAIR and T2f cannot become T2.
MODALITY_PATTERNS = {
    "label": r"seg|segmentation|mask|label|gt",
    "flair": r"flair|t2f|t2[-_]flair",
    "t1c": r"t1[-_]?(?:ce?|gd)|post[-_]?t1",
    "t1": r"t1[nw]?",
    "t2": r"t2w?",
}


def _is_nifti(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith(".nii.gz") or name.endswith(".nii")


def _match_modality(filename: str) -> Optional[str]:
    stem = filename.lower()
    if stem.endswith(".nii.gz"):
        stem = stem[:-7]
    elif stem.endswith(".nii"):
        stem = stem[:-4]

    for key, pattern in MODALITY_PATTERNS.items():
        if re.search(rf"(?:^|[-_.])(?:{pattern})(?:[-_.]|$)", stem):
            return key
    return None


def resolve_case_files(case_dir: Path, require_label: bool = True) -> Dict[str, str]:
    """Locate T1, T1c, T2, FLAIR (and optionally label) NIfTI files inside a case directory."""
    if not case_dir.is_dir():
        raise FileNotFoundError(f"Case directory does not exist: {case_dir}")

    nifti_files = sorted(p for p in case_dir.iterdir() if _is_nifti(p))
    found: Dict[str, str] = {}
    for file_path in nifti_files:
        key = _match_modality(file_path.name)
        # KaggleHub can unpack a modality to a .nii directory containing one scan.
        if file_path.is_dir() and key:
            scans = [p for p in file_path.iterdir() if p.is_file() and _is_nifti(p)]
            if len(scans) != 1 or _match_modality(scans[0].name) != key:
                raise ValueError(f"Expected one matching {key} scan inside {file_path}")
            file_path = scans[0]
        if not file_path.is_file():
            continue
        if key in found:
            raise ValueError(f"Ambiguous {key} in {case_dir}")
        if key:
            found[key] = str(file_path)

    required = ["t1", "t1c", "t2", "flair"] + (["label"] if require_label else [])
    missing = [k for k in required if k not in found]
    if missing:
        found_names = [p.name for p in nifti_files]
        raise FileNotFoundError(
            f"Missing modalities {missing} in {case_dir}. Found files: {found_names}"
        )

    return {
        "image": [found["t1"], found["t1c"], found["t2"], found["flair"]],
        **({"label": found["label"]} if require_label else {}),
    }


TRAIN_DIR_CANDIDATES: List[str] = ["train", "Train", "training", "train_data"]
TEST_DIR_CANDIDATES: List[str] = ["test_inputs", "test", "Test", "test_data"]


def _find_subdir(root: Path, candidates: List[str]) -> Path:
    for name in candidates:
        p = root / name
        if p.exists() and p.is_dir():
            return p
    entries = [p.name for p in sorted(root.iterdir())] if root.is_dir() else []
    raise FileNotFoundError(
        f"None of {candidates} found under {root}. Existing entries: {entries}"
    )


def resolve_data_root(data_root: str | Path) -> Path:
    """Resolve effective dataset root, unwrapping nested folders like 'participants/'."""
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    if any((root / name).is_dir() for name in TRAIN_DIR_CANDIDATES + TEST_DIR_CANDIDATES):
        return root

    queue: List[Tuple[Path, int]] = [(root, 0)]
    while queue:
        cur, depth = queue.pop(0)
        if depth >= 3:
            continue
        for sub in sorted(p for p in cur.iterdir() if p.is_dir()):
            if any((sub / name).is_dir() for name in TRAIN_DIR_CANDIDATES + TEST_DIR_CANDIDATES):
                return sub
            queue.append((sub, depth + 1))
    return root


def _extract_case_ids_from_csv(csv_path: Path) -> List[str]:
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    col = next((c for c in df if c.lower() in {"case_id", "subject_id", "patient_id", "id"}), df.columns[0])
    ids = df[col].tolist()
    if not ids or len(set(ids)) != len(ids) or any(
        not cid or cid != cid.strip() or cid in {".", ".."} or "/" in cid or "\\" in cid
        for cid in ids
    ):
        raise ValueError(f"Invalid or duplicate case IDs in {csv_path}")
    return ids


def check_geometry(record: Dict, expected_shape=None):
    """Check headers without decoding the MRI data."""
    expected_shape = expected_shape or VOLUME_SHAPE
    paths = list(record["image"])
    if "label" in record:
        paths.append(record["label"])
    ref = nib.load(paths[0])
    if ref.shape != expected_shape or not np.isfinite(ref.affine).all():
        raise ValueError(f"Invalid input geometry for {record['case_id']}, expected {expected_shape}")
    for path in paths[1:]:
        image = nib.load(path)
        if image.shape != ref.shape or not np.allclose(image.affine, ref.affine, atol=1e-5, rtol=0):
            raise ValueError(f"Unaligned input {path}")
    return ref


def discover_train_cases(data_root: str | Path) -> List[Dict]:
    """Discover all training cases from train_manifest.csv or train/ subdirectories."""
    raw_root = Path(data_root)
    root = resolve_data_root(raw_root)
    train_dir = _find_subdir(root, TRAIN_DIR_CANDIDATES)
    manifest_path = root / "train_manifest.csv"
    if not manifest_path.exists() and raw_root != root:
        alt_manifest = raw_root / "train_manifest.csv"
        if alt_manifest.exists():
            manifest_path = alt_manifest

    if manifest_path.exists():
        case_ids = _extract_case_ids_from_csv(manifest_path)
    else:
        case_ids = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])

    records: List[Dict] = []
    for cid in case_ids:
        case_dir = train_dir / str(cid)
        files = resolve_case_files(case_dir, require_label=True)
        records.append({"case_id": str(cid), **files})
    return records


def discover_test_cases(data_root: str | Path, *, require_manifest: bool = False) -> List[Dict]:
    """Discover all test cases ordered by test_case_ids.csv."""
    raw_root = Path(data_root)
    root = resolve_data_root(raw_root)
    test_dir = _find_subdir(root, TEST_DIR_CANDIDATES)
    ids_csv = root / "test_case_ids.csv"
    if not ids_csv.exists() and raw_root != root:
        alt_csv = raw_root / "test_case_ids.csv"
        if alt_csv.exists():
            ids_csv = alt_csv

    if ids_csv.exists():
        case_ids = _extract_case_ids_from_csv(ids_csv)
    elif require_manifest:
        raise FileNotFoundError(ids_csv)
    else:
        print(f"Warning: test_case_ids.csv not found in {root}; using sorted test subdirectories.")
        case_ids = sorted([d.name for d in test_dir.iterdir() if d.is_dir()])

    records: List[Dict] = []
    for cid in case_ids:
        case_dir = test_dir / str(cid)
        files = resolve_case_files(case_dir, require_label=False)
        records.append({"case_id": str(cid), **files})
    return records


def inspect_dataset(data_root: str | Path) -> None:
    """Print dataset diagnostics for verification before training."""
    raw_root = Path(data_root)
    root = resolve_data_root(raw_root)
    print(f"Dataset root: {raw_root}")
    print("Top-level entries:", [p.name for p in sorted(raw_root.iterdir())])
    if root != raw_root:
        print(f"Resolved dataset root: {root}")
        print("Resolved entries:", [p.name for p in sorted(root.iterdir())])

    train_cases = discover_train_cases(raw_root)
    test_cases = discover_test_cases(raw_root, require_manifest=True)
    if len(train_cases) != TRAIN_COUNT or len(test_cases) != TEST_COUNT:
        raise ValueError(f"Expected {TRAIN_COUNT} train and {TEST_COUNT} test cases, "
                         f"found {len(train_cases)} and {len(test_cases)}")
    if {r["case_id"] for r in train_cases} & {r["case_id"] for r in test_cases}:
        raise ValueError("Train and test case IDs overlap")
    for record in tqdm(train_cases + test_cases, desc="Checking input geometry"):
        check_geometry(record)
    print(f"Discovered {len(train_cases)} train cases and {len(test_cases)} test cases.")

    sample = train_cases[0]
    img = nib.load(sample["image"][0])
    seg = nib.load(sample["label"])
    seg_data = np.asarray(seg.dataobj, dtype=np.int16)
    print(f"Sample train case '{sample['case_id']}':")
    print(f"  Image shape: {img.shape}, zooms: {img.header.get_zooms()[:3]}")
    print(f"  Mask shape:  {seg.shape}, unique labels: {np.unique(seg_data).tolist()}")


def create_stratified_splits(
    data_root: str | Path,
    output_csv: str | Path,
    num_folds: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Create stratified k-fold splits based on ET presence and WT volume quartile."""
    records = discover_train_cases(data_root)
    rows = []
    for rec in tqdm(records, desc="Scanning training masks for stratified split"):
        seg = np.asarray(nib.load(rec["label"]).dataobj)
        if not np.isin(seg, [0, 1, 2, 3]).all():
            raise ValueError(f"Invalid training labels in {rec['case_id']}")
        wt_vox = int(np.sum(seg > 0))
        tc_vox = int(np.sum((seg == 1) | (seg == 3)))
        et_vox = int(np.sum(seg == 3))
        rows.append(
            {
                "case_id": rec["case_id"],
                "wt_voxels": wt_vox,
                "tc_voxels": tc_vox,
                "et_voxels": et_vox,
                "has_et": int(et_vox > 0),
            }
        )

    df = pd.DataFrame(rows)
    # Stratify jointly on ET presence and WT volume quartile
    wt_bins = pd.qcut(df["wt_voxels"], q=4, labels=False, duplicates="drop")
    strat_key = df["has_et"].astype(str) + "_" + wt_bins.astype(str)

    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)
    df["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(skf.split(df, strat_key)):
        df.loc[val_idx, "fold"] = fold_idx

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved {num_folds}-fold stratified splits to {out_path}")
    print(df.groupby("fold")[["has_et", "wt_voxels", "et_voxels"]].agg(["count", "mean"]))
    return df


def load_fold_records(
    data_root: str | Path,
    splits_csv: str | Path,
    val_fold: int,
) -> Tuple[List[Dict], List[Dict]]:
    """Return (train_records, val_records) for a given fold."""
    all_records = {r["case_id"]: r for r in discover_train_cases(data_root)}
    splits_df = pd.read_csv(splits_csv, dtype={"case_id": str}, keep_default_na=False)
    ids = splits_df["case_id"]
    if ids.duplicated().any() or set(ids) != set(all_records):
        raise ValueError("Split must cover every training case exactly once")

    train_records = [
        all_records[cid]
        for cid in splits_df.loc[splits_df["fold"] != val_fold, "case_id"]
    ]
    val_records = [
        all_records[cid]
        for cid in splits_df.loc[splits_df["fold"] == val_fold, "case_id"]
    ]
    if not train_records or not val_records:
        raise RuntimeError(
            f"Empty split for fold {val_fold}: train={len(train_records)}, val={len(val_records)}"
        )
    return train_records, val_records
