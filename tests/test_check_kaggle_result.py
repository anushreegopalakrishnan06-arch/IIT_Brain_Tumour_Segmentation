"""Run the saved-output notebook with tiny CPU checkpoints and a fake Kaggle API."""
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def notebook():
    path = Path(__file__).resolve().parents[1] / "notebooks/check_kaggle_result.ipynb"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    ns = {}
    exec("".join(cells[1]["source"]), ns)
    compile("".join(cells[2]["source"]), "colab", "exec")
    return ns


@pytest.mark.parametrize("state", ["ERROR", "RUNNING", "QUEUED", "COMPLETE"])
def test_status_only_downloads_completed_run(notebook, tmp_path, monkeypatch, state):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["client", "test/pixels-t4-resume-0123456789"])
    downloads = []
    api = SimpleNamespace(
        get_config_value=lambda k: "test",
        kernels_status=lambda k: SimpleNamespace(status=SimpleNamespace(name=state)),
        kernels_output=lambda *args, **kw: downloads.append(kw["file_pattern"]),
    )
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=api))
    exec(notebook["CLIENT"], {})
    assert Path("state.txt").read_text() == state
    if state == "COMPLETE":
        assert re.match(downloads[0], "private_resume/recovered_1234abcd.csv")
        assert re.match(downloads[0], "private_resume/best_model.pt")
        assert not re.match(downloads[0], "../last.pt")
        assert not re.match(downloads[0], "private_resume/train.log")
    else:
        assert downloads == []


def test_early_stop_backup_and_changed_files(notebook, tmp_path):
    split = tmp_path / "splits.csv"
    split.write_text("synthetic split")
    root = tmp_path / "private_resume"
    root.mkdir()
    (root / "config_resolved.yaml").write_text("seed: 42")
    (root / "training_progress.csv").write_text("synthetic progress")
    (root / "preprocessing.csv").write_text("synthetic preprocessing")
    header = "session_id,start_epoch,end_epoch,gpu_name,duration_sec,cumulative_gpu_hours\n"
    (root / "sessions.csv").write_text(header + "b,13,16,Tesla T4,1800,3.5\n")
    (root / "recovered_01234567.csv").write_text(header + "a,1,12,Tesla T4,10800,3\n")
    (root / "epochs.csv").write_text("epoch,session_id,val_score_85,val_dice_mean\n" + "".join(
        f"{i},{'a' if i <= 12 else 'b'},{70 if i == 13 else 69},0.83\n" for i in range(1,17)))
    state = dict(config={"seed": 42}, best_dice=.83, best_rank=(70, .77),
                 model_state={"weight": torch.ones(1)})
    torch.save(dict(**state, epoch=13), root / "best_model.pt")
    torch.save(dict(**state, epoch=16, cumulative_gpu_hours=3.49,
                    optimizer_state={"state": {}}, split_hash=notebook["digest"](split)), root / "last.pt")
    report = notebook["inspect_run"](root, split)
    assert report["last_epoch"] == 16 and report["best_epoch"] == 13
    dest = tmp_path / "backup"
    for _ in range(2):
        notebook["save_verified"](root, dest, report)
    assert json.loads((dest / "verified_result.json").read_text())["recorded_training_hours"] == 3.5
    (dest / "epochs.csv").write_text("preserve")
    with pytest.raises(ValueError, match="Different Drive copy"):
        notebook["save_verified"](root, dest, report)
    assert (dest / "epochs.csv").read_text() == "preserve"
    split.write_text("changed")
    with pytest.raises(ValueError, match="split"):
        notebook["inspect_run"](root, split)
