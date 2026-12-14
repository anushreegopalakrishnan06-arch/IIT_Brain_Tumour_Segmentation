"""Dataset discovery and stratified k-fold split generation for Pixels to Prognosis."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

# Modality search order matters: match T1c before T1!
MODALITY_PATTERNS: List[Tuple[str, List[str]]] = [
    ("t1c", [r"t1ce", r"t1c", r"t1_ce", r"t1-ce", r"t1_gd", r"t1gd", r"post[-_]?t1"]),
    ("t1", [r"(?:^|[_\-])t1n?(?:[_\-.]|$)", r"t1"]),
    ("t2", [r"(?:^|[_\-])t2w?(?:[_\-.]|$)", r"t2"]),
    ("flair", [r"flair", r"t2f", r"t2_flair", r"t2-flair"]),
]

MASK_PATTERNS: List[str] = [r"seg", r"mask", r"label", r"gt"]


def _is_nifti(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith(".nii.gz") or name.endswith(".nii")


def _match_modality(filename: str) -> Optional[str]:
    stem = filename.lower()
    if stem.endswith(".nii.gz"):
        stem = stem[:-7]
    elif stem.endswith(".nii"):
        stem = stem[:-4]

    for mask_pat in MASK_PATTERNS:
        if re.search(rf"(?:^|[_\-]){mask_pat}(?:[_\-]|$)", stem):
            return "label"

    for mod_name, patterns in MODALITY_PATTERNS:
        for pat in patterns:
            if re.search(pat, stem):
                return mod_name
    return None


def resolve_case_files(case_dir: Path, require_label: bool = True) -> Dict[str, str]:
    """Locate T1, T1c, T2, FLAIR (and optionally label) NIfTI files inside a case directory."""
    if not case_dir.is_dir():
        raise FileNotFoundError(f"Case directory does not exist: {case_dir}")

    nifti_files = sorted([p for p in case_dir.iterdir() if p.is_file() and _is_nifti(p)])
    found: Dict[str, str] = {}
    for file_path in nifti_files:
        key = _match_modality(file_path.name)
        if key and key not in found:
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
        **({"label": found["label"]} if "label" in found else {}),
    }


def _find_subdir(root: Path, candidates: List[str]) -> Path:
    for name in candidates:
        p = root / name
        if p.exists() and p.is_dir():
            return p
    raise FileNotFoundError(f"None of {candidates} found under {root}")


def _extract_case_ids_from_csv(csv_path: Path) -> List[str]:
    df = pd.read_csv(csv_path)
    for col in ["case_id", "id", "Case_ID", "Subject_ID", "patient_id"]:
        if col in df.columns:
            return df[col].astype(str).tolist()
    return df.iloc[:, 0].astype(str).tolist()


def discover_train_cases(data_root: str | Path) -> List[Dict]:
    """Discover all training cases from train_manifest.csv or train/ subdirectories."""
    root = Path(data_root)
    train_dir = _find_subdir(root, ["train", "Train", "training"])
    manifest_path = root / "train_manifest.csv"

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


def discover_test_cases(data_root: str | Path) -> List[Dict]:
    """Discover all test cases ordered by test_case_ids.csv."""
    root = Path(data_root)
    test_dir = _find_subdir(root, ["test_inputs", "test", "Test"])
    ids_csv = root / "test_case_ids.csv"
    if not ids_csv.exists():
        raise FileNotFoundError(f"test_case_ids.csv not found in {root}")

    case_ids = _extract_case_ids_from_csv(ids_csv)
    records: List[Dict] = []
    for cid in case_ids:
        case_dir = test_dir / str(cid)
        files = resolve_case_files(case_dir, require_label=False)
        records.append({"case_id": str(cid), **files})
    return records


def inspect_dataset(data_root: str | Path) -> None:
    """Print dataset diagnostics for verification before training."""
    root = Path(data_root)
    print(f"Dataset root: {root}")
    print("Top-level entries:", [p.name for p in sorted(root.iterdir())])

    train_cases = discover_train_cases(root)
    test_cases = discover_test_cases(root)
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
        seg = np.asarray(nib.load(rec["label"]).dataobj, dtype=np.int16)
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
    splits_df = pd.read_csv(splits_csv)
    splits_df["case_id"] = splits_df["case_id"].astype(str)

    train_records = [
        all_records[cid]
        for cid in splits_df.loc[splits_df["fold"] != val_fold, "case_id"]
        if cid in all_records
    ]
    val_records = [
        all_records[cid]
        for cid in splits_df.loc[splits_df["fold"] == val_fold, "case_id"]
        if cid in all_records
    ]
    if not train_records or not val_records:
        raise RuntimeError(
            f"Empty split for fold {val_fold}: train={len(train_records)}, val={len(val_records)}"
        )
    return train_records, val_records
