"""Check the Colab retry path without network access, account data or GPUs."""

import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest


@pytest.fixture
def launcher(tmp_path):
    notebook = Path(__file__).resolve().parents[1] / "notebooks/start_kaggle_from_drive.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    source = "".join(cells[-1]["source"]).split("with tempfile.TemporaryDirectory(")[0]
    receipt = tmp_path / "launch.json"
    log = tmp_path / "download (1).txt"
    receipt.touch()
    log.touch()
    digests = dict(zip([receipt, log], re.findall(r'[0-9a-f]{64}', source)))
    calls = []
    states = iter(["ERROR", "QUEUED"])

    def api(work, action, owner):
        calls.append(action)
        if action == "status":
            return {"state": next(states)}
        return {"ready": True}

    env = dict(RECEIPT=receipt, FILES={}, json=json, re=re, kaggle_call=api,
               verify_files=lambda: None, sha256_file=digests.__getitem__,
               fetch_notebook=lambda: b"fixture", input=lambda prompt: "RETRY")
    exec(source, env)
    env["time"] = SimpleNamespace(sleep=lambda seconds: None)
    job = dict(kernel="test/pixels-t4-resume-0123456789",
               dataset="test/pixels-t4-checkpoints-0123456789", sizes={})
    return env, calls, job


@pytest.mark.parametrize("status", ["RUNNING", "QUEUED", "COMPLETE", "unknown", "CANCELLED"])
def test_no_retry_unless_failed(tmp_path, launcher, status):
    env, calls, job = launcher
    assert not env["retry_recovery"](tmp_path, {"owner": "test"}, job, status)
    assert calls == []


def test_retry_reuses_private_dataset_once(tmp_path, launcher):
    env, calls, job = launcher
    args = tmp_path, {"owner": "test"}, job, "ERROR"
    assert env["retry_recovery"](*args)
    assert not env["retry_recovery"](*args)
    assert calls == ["access", "ready", "status", "launch", "status"]
    metadata = json.loads((tmp_path / "kernel/kernel-metadata.json").read_text())
    assert metadata["is_private"] is True
    assert metadata["id"] == job["kernel"]
    assert metadata["dataset_sources"] == [job["dataset"]]


def test_changed_state_during_confirmation(tmp_path, launcher):
    env, calls, job = launcher
    env["kaggle_call"] = lambda *args: {"ready": True, "state": "RUNNING"}
    assert not env["retry_recovery"](tmp_path, {"owner": "test"}, job, "ERROR")
    assert not (tmp_path / "kaggle-epoch12-recovery-retry.json").exists()
