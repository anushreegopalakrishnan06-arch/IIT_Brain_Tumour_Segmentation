"""Read-only comparison of Kaggle downloads with the original test predictions."""
import ast
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest


def load_audit():
    path = Path(__file__).parents[1] / "notebooks/audit_kaggle_masks.ipynb"
    notebook = json.loads(path.read_text())
    for cell in notebook["cells"][1:]:
        assert not cell["outputs"] and cell["execution_count"] is None
        compile("".join(cell["source"]), "audit", "exec")
    env = {}
    exec("".join(notebook["cells"][1]["source"]), env)
    sdk = ast.parse(env["CLIENT"])
    operations = {n.attr for n in ast.walk(sdk) if isinstance(n, ast.Attribute)
                  and isinstance(n.value, ast.Name) and n.value.id == "api"}
    assert operations == {"get_config_value", "dataset_download_files", "competition_list_topics"}
    return env


@pytest.mark.parametrize("mode", ["exact", "expanded", "absent", "changed", "duplicate", "other", "bad_log"])
def test_compare_files(tmp_path, mode):
    audit = load_audit()
    masks = {f"R2-{i:04d}": bytes([i]) * 10 for i in range(115)}
    original = tmp_path / "predictions.zip"
    with ZipFile(original, "w") as z:
        for case, data in masks.items():
            z.writestr(case + ".nii.gz", gzip.compress(data))
    with pytest.raises(ValueError, match="differs"):
        audit["reference"](original)
    audit["EXPECTED"] = hashlib.sha256(original.read_bytes()).hexdigest()
    ref = audit["reference"](original)
    with ZipFile(tmp_path/"dataset.zip", "w") as z:
        z.writestr("log.csv", b"log" if mode != "bad_log" else b"x")
        if mode in ("exact", "bad_log"):
            z.write(original, "predictions.zip")
        else:
            for case, data in masks.items():
                if case == "R2-0001":
                    if mode == "absent":
                        continue
                    if mode == "changed":
                        data = b"different"
                    if mode == "duplicate":
                        z.writestr("copies/" + case + ".nii.gz", gzip.compress(data))
                z.writestr("predictions/" + case + ".nii", data)
            if mode == "other":
                z.writestr("R2-7777.nii", b"unexpected")
    report = audit["compare"](tmp_path/"dataset.zip", ref, {"log.csv": audit["digest"](b"log")})
    assert report["correct_package"] == (mode == "exact")
    assert report["matching_masks"] == (114 if mode in ("absent", "changed") else 115)
    assert report["missing"] == (["R2-0001"] if mode == "absent" else [])
    assert report["changed"] == (["R2-0001"] if mode == "changed" else [])
    assert report["duplicates"] == (["R2-0001"] if mode == "duplicate" else [])
    assert report["unexpected"] == (1 if mode == "other" else 0)
    assert report["supporting_mismatch"] == (["log.csv"] if mode == "bad_log" else [])
