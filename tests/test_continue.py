"""Test the epoch 20 continuation without launching a GPU job."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

BASE = Path(__file__).parents[1] / "notebooks"


@pytest.fixture
def launch():
    nb = json.loads((BASE / "continue_from_epoch_20.ipynb").read_text())
    env = {}
    exec("".join(nb["cells"][1]["source"]), env)
    compile("".join(nb["cells"][2]["source"]), "launcher", "exec")
    compile(env["CLIENT"], "client", "exec")
    return env


def test_private_gpu_job_and_one_launch(launch, tmp_path, monkeypatch):
    source = "tester/pixels-t4-resume-0123456789"
    (tmp_path/"kaggle-epoch12-recovery-retry.json").write_text(json.dumps({"kernel":source}))
    raw = (BASE/"kaggle_resume.ipynb").read_bytes()
    response = SimpleNamespace(content=raw, raise_for_status=lambda:None)
    monkeypatch.setattr(launch["requests"], "get", lambda *a,**kw:response)
    calls = []
    def client(work,action,src,dst,user):
        calls.append(action)
        return {"lookup":"NEW","launch":"ACCEPTED","collect":"RUNNING"}[action]
    launch.update(call=client, verified_files=lambda private:{})
    launch["execute"](tmp_path,tmp_path,None)
    launch["execute"](tmp_path,tmp_path,None)
    assert calls == ["lookup","launch","collect"]
    kernel = tmp_path/"kernel"
    meta = json.loads((kernel/"kernel-metadata.json").read_text())
    assert meta["is_private"] and meta["enable_gpu"] and meta["kernel_sources"] == [source]
    assert meta["competition_sources"] == ["pixels-to-prognosis-round-2"]
    assert meta["id"] != source
    job = json.loads((kernel/meta["code_file"]).read_text())
    steps = []
    for c in job["cells"]:
        code = "".join(c["source"])
        if c["cell_type"] == "code" and not code.startswith("%%"):
            compile(code,"cell","exec")
            steps.append(code)
    script = "\n".join(steps)
    assert 'os.environ["CUDA_VISIBLE_DEVICES"] = "0"' in script
    assert 'run("train", *training_args, "--resume", "--expect-epoch", 20, "--stop-at", 24)' in script
    assert script.count('run("train"') == 2 and "--inspect-only" in script
    assert 'run("infer"' not in script and "userdata" not in script
    with pytest.raises(ValueError):
        launch["build_job"](raw+b" ",{})


def test_verify_drive(launch,tmp_path):
    root = tmp_path/"private_resume"
    root.mkdir()
    (tmp_path/"splits.csv").write_text("fixture")
    names = ["epochs.csv","sessions.csv","training_progress.csv","recovered_12345678.csv",
             "last.pt","best_model.pt","config_resolved.yaml","preprocessing.csv"]
    for name in names:
        (root/name).write_text(name)
    hashes = {n:launch["digest"](root/n) for n in names}
    launch.update(MODEL=hashes["best_model.pt"],SPLIT=launch["digest"](tmp_path/"splits.csv"))
    report = dict(last_epoch=20,best_epoch=19,recorded_training_hours=4.9,sha256=hashes)
    (root/"verified_result.json").write_text(json.dumps(report))
    assert launch["verified_files"](tmp_path) == hashes
    (root/"last.pt").write_text("changed")
    with pytest.raises(ValueError):
        launch["verified_files"](tmp_path)
    report["recorded_training_hours"]=9
    (root/"verified_result.json").write_text(json.dumps(report))
    with pytest.raises(ValueError,match="usage"):
        launch["verified_files"](tmp_path)


def test_continue_original_model_retained(launch,tmp_path):
    root = tmp_path/"out"
    root.mkdir()
    for name in ["training_progress.csv","recovered_12345678.csv","last.pt","best_model.pt",
                 "config_resolved.yaml","preprocessing.csv","continuation_preprocessing.csv"]:
        (root/name).write_text(name)
    (root/"epochs.csv").write_text("epoch\n"+"".join(f"{i}\n" for i in range(1,25)))
    (root/"sessions.csv").write_text("start_epoch,end_epoch,cumulative_gpu_hours\n21,24,6\n")
    launch["MODEL"] = launch["digest"](root/"best_model.pt")
    dst = tmp_path/"private_continue"
    launch["collect"](root,dst)
    assert json.loads((dst/"verified_continue.json").read_text())["last_epoch"]==24
    (root/"last.pt").write_text("different")
    with pytest.raises(ValueError,match="backup"):
        launch["collect"](root,dst)
