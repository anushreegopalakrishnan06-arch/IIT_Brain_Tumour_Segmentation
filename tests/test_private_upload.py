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


@pytest.mark.parametrize("temporary", [True, False])
def test_resume_after_status_forbidden(tmp_path, monkeypatch, temporary):
    import time
    from unittest.mock import Mock

    monkeypatch.chdir(tmp_path)
    receipt = tmp_path / "submission_status.json"
    monkeypatch.setattr(sys, "argv", ["mock", str(receipt)])
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(time, "sleep", lambda _: None)
    env = helper()
    job = dict(owner="me", dataset="me/outputs", notebook="me/notebook", sizes={"predictions.zip": 17})
    with pytest.raises(ValueError, match="Missing original"):
        env["resume"](job, receipt, True)
    receipt.write_text(json.dumps(dict(job, state="PROCESSING_DATASET", uploaded=True, http=403)))
    env["resume"](job, receipt, True)
    assert job["uploaded"] and "http" not in job
    Path("request.json").write_text(json.dumps(job))
    denied = RuntimeError("private diagnostic")
    denied.response = Obj(status_code=403)
    listing = Obj(next_page_token="", files=[Obj(name="predictions.zip", total_bytes=17)])
    Path("data").mkdir()
    Path("data/predictions.zip").write_bytes(b"x" * 17)
    responses = [denied, Obj(files=[]), listing] if temporary else [denied] * 8
    api = Obj(get_config_value=lambda _: "me", competitions_list=lambda **k: Obj(competitions=[]),
              dataset_list_files=Mock(side_effect=responses),
              dataset_download_file=lambda ref, name, path, **kw: (Path(path)/name).write_bytes(b"x" * 17),
              kernels_list_with_response=lambda **k: Obj(kernels=[], next_page_token=""),
              kernels_push=Mock(return_value=Obj(error=None)),
              kernels_status=lambda ref: Obj(status="COMPLETE"))
    monkeypatch.setitem(sys.modules, "kaggle", Obj(api=api))
    if temporary:
        exec(env["CLIENT"], {})
        api.kernels_push.assert_called_once_with("kernel")
        assert json.loads(receipt.read_text())["state"] == "READY_FOR_WRITEUP"
    else:
        with pytest.raises(SystemExit):
            exec(env["CLIENT"], {})
        api.kernels_push.assert_not_called()
        saved = json.loads(receipt.read_text())
        assert saved["state"] == "CHECK_DATASET_ACCESS" and saved["file_http"] == 403
    assert "private diagnostic" not in receipt.read_text()
    assert api.dataset_list_files.call_count == len(responses)


@pytest.mark.parametrize("mode", ["preserved", "expanded_again", "public", "tampered", "newer"])
def test_transport_archive(tmp_path, monkeypatch, mode):
    import gzip
    import shutil
    from contextlib import nullcontext
    from zipfile import ZipFile

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(sys, "argv", ["test", "status.json"])
    data = Path("data")
    data.mkdir()
    original = data / "predictions.zip"
    for i in range(8):
        (data / f"log{i}").write_bytes(b"abc")
    remote = {p.name: p.stat().st_size for p in data.iterdir()}
    with ZipFile(original, "w") as z:
        for i in range(115):
            z.writestr(f"{i}.nii.gz", gzip.compress(b"mask"))
            remote[f"predictions/{i}.nii"] = 4
    sizes = {p.name: p.stat().st_size for p in data.iterdir()}
    job = dict(owner="me", dataset="me/outputs", notebook="me/notebook",
               sizes=sizes, uploaded=True, repair=True)
    Path("request.json").write_text(json.dumps(job))
    calls = []

    def create(folder, *args, **kwargs):
        assert kwargs["delete_old_versions"] is False
        with ZipFile(Path(folder) / "archive.zip") as z:
            assert set(z.namelist()) == set(sizes)
            assert z.read("predictions.zip") == original.read_bytes()
        calls.append("version")
        return Obj(error=None)

    def files(ref, page_size, page_token=None):
        items = remote if ref == "me/outputs" or mode == "expanded_again" else sizes
        offset = int(page_token or 0)
        records = [Obj(name=k, total_bytes=v) for k, v in items.items()]
        return Obj(dataset_files=records[offset:offset + page_size],
                   next_page_token="100" if len(records) > offset + page_size else "")

    def download(ref, name, path, **kwargs):
        assert ref == "me/outputs/2"
        if mode == "tampered":
            (Path(path) / name).write_bytes(b"bad")
        else:
            shutil.copyfile(original, Path(path) / name)

    info = Obj(ref="me/outputs", is_private=mode != "public",
               current_version_number=3 if mode == "newer" else 1)
    client = Obj(datasets=Obj(dataset_api_client=Obj(get_dataset=lambda r: info)))
    api = Obj(get_config_value=lambda _: "me", competitions_list=lambda **k: Obj(competitions=[]),
              build_kaggle_client=lambda: nullcontext(client), dataset_list_files=files,
              dataset_create_version=create, dataset_download_file=download,
              kernels_list_with_response=lambda **k: Obj(kernels=[], next_page_token=""),
              kernels_push=lambda _: Obj(error=None), kernels_status=lambda ref: Obj(status="COMPLETE"))
    monkeypatch.setitem(sys.modules, "kaggle", Obj(api=api))
    monkeypatch.setitem(sys.modules, "kagglesdk.datasets.types.dataset_api_service", Obj(ApiGetDatasetRequest=Obj))
    code = helper()["CLIENT"]
    if mode == "public":
        with pytest.raises(ValueError, match="private dataset"):
            exec(code, {})
        assert not calls
        return
    if mode in {"newer", "tampered"}:
        with pytest.raises(SystemExit):
            exec(code, {})
    else:
        exec(code, {})
    saved = json.loads(Path("status.json").read_text())
    expected = dict(preserved="READY_FOR_WRITEUP", expanded_again="DATASET_MISMATCH",
                    tampered="ARCHIVE_HASH_MISMATCH", newer="DATASET_MISMATCH")
    assert saved["state"] == expected[mode]
    assert calls == ([] if mode == "newer" else ["version"])
    if mode == "preserved":
        assert saved["verified_archive"] and saved["cpu_complete"]
