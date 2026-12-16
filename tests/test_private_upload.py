"""Exercise the upload notebook without a network or real credentials."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest


def helper():
    file = Path(__file__).parents[1] / "notebooks/prepare_kaggle_files.ipynb"
    nb = json.loads(file.read_text())
    for c in nb["cells"][1:]:
        assert c["outputs"] == [] and c["execution_count"] is None
        compile("".join(c["source"]), "helper", "exec")
    env = {}
    exec("".join(nb["cells"][1]["source"]), env)
    return env


def test_staging(tmp_path):
    import hashlib
    from zipfile import ZipFile

    env = helper()
    data = tmp_path / "prediction_export/dataset"
    review = tmp_path / "submission_review"
    data.mkdir(parents=True)
    review.mkdir()
    (data / "unrelated.csv").touch()
    for name in env["EXPECTED"]:
        p = (review if name in (env["CODE"], env["REPORT"]) else data) / name
        if name == env["CODE"]:
            p.write_bytes((Path(__file__).parents[1] / "notebooks" / name).read_bytes())
            assert hashlib.sha256(p.read_bytes()).hexdigest() == env["EXPECTED"][name]
        elif name == "predictions.zip":
            with ZipFile(p, "w") as z:
                for i in range(115):
                    z.writestr(f"{i}.nii.gz", b"mask")
        else:
            p.write_bytes(b"sample")
        env["EXPECTED"][name] = hashlib.sha256(p.read_bytes()).hexdigest()
    (tmp_path / "kaggle-prediction.json").write_text(json.dumps(dict(
        kernel="tester/pixels-t4-predict-abcdef1234", model=env["EXPECTED"]["best_model.pt"])))
    job = env["prepare"](tmp_path, tmp_path)
    assert len(job["sizes"]) == 9 and "unrelated.csv" not in job["sizes"]
    cfg = json.loads((tmp_path / "kernel/kernel-metadata.json").read_text())
    assert cfg["is_private"] and not cfg["enable_gpu"] and not cfg["enable_internet"]
    assert not any(v for k, v in cfg.items() if k.endswith("_sources"))
    (data / "best_model.pt").write_bytes(b"edited")
    new = tmp_path / "new"
    new.mkdir()
    with pytest.raises(ValueError, match="differs"):
        env["prepare"](tmp_path, new)


@pytest.mark.parametrize("mode", ["ready", "wrong_owner", "expanded", "uncertain", "closed"])
def test_kaggle_client(tmp_path, monkeypatch, mode):
    from datetime import datetime, timezone

    monkeypatch.chdir(tmp_path)
    receipt = tmp_path / "receipt.json"
    monkeypatch.setattr(sys, "argv", ["mock", str(receipt)])
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    calls = []
    job = dict(owner="me", dataset="me/outputs", notebook="me/notebook",
               sizes={"predictions.zip": 17}, attempted=mode == "uncertain")
    Path("data").mkdir()
    Path("data/dataset-metadata.json").touch()
    Path("data/predictions.zip").touch()

    def upload(folder, public, **kwargs):
        assert not public
        calls.append(folder)
        return Obj(error=None)

    def push(folder):
        calls.append(folder)
        return Obj(error=None)

    comp = Obj(ref="pixels-to-prognosis", deadline=datetime(2001, 1, 1, tzinfo=timezone.utc))
    api = Obj(
        get_config_value=lambda _: "them" if mode == "wrong_owner" else "me",
        competitions_list=lambda **k: Obj(competitions=[comp] if mode == "closed" else []),
        dataset_list_with_response=lambda **k: Obj(datasets=[], next_page_token=""),
        dataset_create_new=upload, dataset_status=lambda ds: "ready",
        dataset_list_files=lambda *a, **k: Obj(next_page_token="", files=[
            Obj(name="mask.nii.gz" if mode == "expanded" else "predictions.zip", total_bytes=17)]),
        kernels_list_with_response=lambda **k: Obj(kernels=[], next_page_token=""),
        kernels_push=push, kernels_status=lambda ref: Obj(status="COMPLETE"))
    monkeypatch.setitem(sys.modules, "kaggle", Obj(api=api))
    Path("request.json").write_text(json.dumps(job))
    client = helper()["CLIENT"]
    if mode == "ready":
        exec(client, {})
        assert json.loads(receipt.read_text())["state"] == "READY_FOR_WRITEUP"
        Path("request.json").write_text(receipt.read_text())
        exec(client, {})
        assert calls == ["data", "kernel"]
    elif mode == "wrong_owner":
        with pytest.raises(ValueError, match="Wrong account"):
            exec(client, {})
        assert not calls
    else:
        with pytest.raises(SystemExit):
            exec(client, {})
        result = {"expanded": "DATASET_MISMATCH", "uncertain": "REVIEW_PREVIOUS_REQUEST",
                  "closed": "DEADLINE_PASSED"}
        assert json.loads(receipt.read_text())["state"] == result[mode]
        assert calls == ([] if mode == "closed" else ["data"])
