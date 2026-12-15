"""Exercise the CPU launch and collect paths without credentials or a GPU."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest

BASE = Path(__file__).resolve().parents[1] / "notebooks"


@pytest.fixture
def pipeline():
    cells = json.loads((BASE / "predict_from_kaggle.ipynb").read_text())["cells"]
    ns = {}
    exec("".join(cells[1]["source"]), ns)
    compile("".join(cells[2]["source"]), "colab", "exec")
    compile(ns["CLIENT"], "client", "exec")
    return ns


def test_job_only_inspects_and_predicts(pipeline):
    raw = (BASE / "kaggle_resume.ipynb").read_bytes()
    with pytest.raises(ValueError, match="revision"):
        pipeline["build_job"](raw + b" ", {})
    cells = pipeline["build_job"](raw, {})["cells"]
    steps = []
    for cell in cells:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and not source.startswith("%%writefile"):
            compile(source, "prediction", "exec")
            steps.append(source)
    code = "\n".join(steps)
    assert code.count('run("train"') == 1 and '"--inspect-only"' in code
    assert "--resume" not in code and "IIT" not in code
    for module in ("evaluate", "infer", "bundle", "writeup", "visualize"):
        assert f'run("{module}"' in code


def test_duplicate_guard_and_private_inputs(pipeline, tmp_path, monkeypatch):
    source = "test/pixels-t4-resume-0123456789"
    (tmp_path / "kaggle-epoch12-recovery-retry.json").write_text(json.dumps({"kernel": source}))
    requests = []
    def call(work, action, parent, target, userdata):
        requests.append(action)
        if action == "launch":
            assert (tmp_path / "kaggle-prediction.json").exists()
        return {"lookup": "NEW", "launch": "ACCEPTED", "collect": "RUNNING"}[action]

    raw = (BASE / "kaggle_resume.ipynb").read_bytes()
    pipeline.update(call=call, verified_files=lambda p: {})
    response = SimpleNamespace(content=raw, raise_for_status=lambda: None)
    monkeypatch.setattr(pipeline["requests"], "get", lambda *a, **kw: response)
    for _ in range(2):
        pipeline["execute"](tmp_path, tmp_path, None)
    assert requests == ["lookup", "launch", "collect"]
    meta = json.loads((tmp_path / "kernel/kernel-metadata.json").read_text())
    assert meta["kernel_sources"] == [source] and meta["id"] != source
    assert meta["is_private"] and meta["competition_sources"] == ["pixels-to-prognosis"]
    assert not meta["dataset_sources"] and not meta["model_sources"]


def test_mount_detection_and_split_guard(tmp_path, pipeline, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.path", [])
    monkeypatch.setattr("os.environ", {})
    (tmp_path / "input/competitions/pixels-to-prognosis").mkdir(parents=True)
    source = tmp_path / "input/notebooks/user/job/private_resume"
    source.mkdir(parents=True)
    for name in ("best_model.pt", "epochs.csv"):
        (source / name).touch()
    setup = pipeline["SETUP"].replace("/kaggle/", str(tmp_path) + "/")
    exec(setup, pipeline)
    assert pipeline["SOURCE"] == source
    (pipeline["OUT"] / "splits.csv").write_text("different")
    pipeline["sha256_file"] = pipeline["digest"]
    with pytest.raises(ValueError, match="fold"):
        exec(pipeline["FINAL"], pipeline)


def test_collect_checks_115_masks_and_export(tmp_path, pipeline):
    root = tmp_path / "export"
    dest = tmp_path / "backup"
    folder = root / "dataset"
    folder.mkdir(parents=True)
    (root / "media").mkdir()
    for name in ("writeup.md", "media/cover.png", "media/training_curves.png", "dataset/configuration.csv",
                 "dataset/epochs.csv", "dataset/preprocessing.csv", "dataset/sessions.csv", "dataset/best_model.pt"):
        (root / name).write_bytes(b"fixture")
    model = pipeline["MODEL"] = hashlib.sha256(b"fixture").hexdigest()
    (folder / "validation_summary.csv").write_text(f"score_85,checkpoint_sha256\n71,{model}\n")
    archive = folder / "predictions.zip"
    for count in (114, 115):
        with zipfile.ZipFile(archive, "w") as z:
            for i in range(count):
                z.writestr(f"{i}.nii.gz", b"fixture")
        h = pipeline["digest"](archive)
        (folder / "inference.csv").write_text(
            f"cases,duration_sec,checkpoint_sha256,archive_sha256\n115,450,{model},{h}\n")
        if count < 115:
            with pytest.raises(ValueError, match="archive"):
                pipeline["collect"](root, dest)
            assert not dest.exists()
    pipeline["collect"](root, dest)
    assert json.loads((dest / "verified_export.json").read_text())["test_cases"] == 115
    (dest / "writeup.md").write_text("keep")
    with pytest.raises(ValueError, match="differs"):
        pipeline["collect"](root, dest)
    assert (dest / "writeup.md").read_text() == "keep"


def test_watch_existing_job_no_new_launch(pipeline, tmp_path, monkeypatch):
    import time
    source = "test/pixels-t4-resume-0123456789"
    target = "test/pixels-t4-predict-0123456789"
    (tmp_path / "kaggle-epoch12-recovery-retry.json").write_text(json.dumps({"kernel": source}))
    (tmp_path / "kaggle-prediction.json").write_text(json.dumps(
        dict(source=source, kernel=target, model=pipeline["MODEL"])))
    states = iter(["QUEUED", "RUNNING", "COMPLETE"])
    waits, collected = [], []
    monkeypatch.setattr(time, "sleep", waits.append)

    def get_status(work, action, parent, job, userdata):
        assert action == "collect" and parent == source and job == target
        return next(states)

    pipeline.update(call=get_status, collect=lambda folder, dest: collected.append(dest))
    pipeline["execute"](tmp_path, tmp_path, None, wait_minutes=75)
    assert waits == [120, 120]
    assert collected == [tmp_path / "prediction_export"]
    assert json.loads((tmp_path / "prediction_status.json").read_text())["state"] == "COMPLETE"


@pytest.mark.parametrize("state", ["ERROR", "CANCEL_ACKNOWLEDGED", "unexpected", "RUNNING"])
def test_monitor_stops_without_restarting(pipeline, tmp_path, state):
    pipeline["call"] = lambda *args: state
    pipeline["monitor"](tmp_path, tmp_path, "source", "target", None, wait_minutes=0)
    result = json.loads((tmp_path / "prediction_status.json").read_text())
    assert result["state"] == ("UNKNOWN" if state == "unexpected" else state)
    assert not (tmp_path / "prediction_export").exists()
