"""Exercise the public notebook in a fresh, offline CPU review session."""

import json
from pathlib import Path

from scripts.build_submission_notebook import ROOT, TARGET, build_submission


def test_public_source_matches_and_review_is_offline(monkeypatch, tmp_path):
    import subprocess
    import tempfile

    nb = json.loads(TARGET.read_text(encoding="utf-8"))
    assert nb == build_submission()
    assert "accelerator" not in nb["metadata"]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setattr(tempfile, "mkdtemp", lambda **kwargs: str(tmp_path))

    def unexpected(*args, **kwargs):
        raise AssertionError("Review launched a subprocess")

    monkeypatch.setattr(subprocess, "Popen", unexpected)
    env = {}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        assert cell["outputs"] == [] and cell["execution_count"] is None
        if source.startswith("%%writefile "):
            header, text = source.split("\n", 1)
            path = Path(header.split()[1])
            assert not path.is_absolute() and ".." not in path.parts
            assert text == (ROOT / path).read_text().strip("\n") + "\n"
            path.write_text(text)
        else:
            assert "userdata" not in source and "KAGGLE_API_TOKEN" not in source
            exec(source, env)
    assert env["MODE"] == "review"
    assert len(env["modules"]) == len(list((ROOT / "src").rglob("*.py")))
    assert not any(env["OUT"].iterdir())
