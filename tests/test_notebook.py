"""Keep the distributable notebook in sync with the CLI."""

import json

from scripts.build_notebook import ROOT, TARGET, build


def test_notebook_sources():
    notebook = json.loads(TARGET.read_text(encoding="utf-8"))
    assert notebook == build()
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        assert cell["outputs"] == []
        code = "".join(cell["source"])
        if code.startswith("%%writefile"):
            header, source = code.split("\n", 1)
            path = ROOT / header.split()[1]
            assert source == path.read_text(encoding="utf-8").strip("\n") + "\n"
        else:
            compile(code, "notebook", "exec")


def test_platform_detection(monkeypatch):
    import os
    import sys
    from pathlib import Path

    # Both hosts can expose /kaggle/input. Execute only platform detection.
    setup = "".join(build()["cells"][1]["source"])
    detection = setup[setup.index("COLAB = "):setup.index("WORK = ")]
    monkeypatch.setattr(Path, "is_dir", lambda path: str(path) == "/kaggle/input")
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delitem(sys.modules, "google.colab", raising=False)
    ns = {"os": os, "sys": sys, "Path": Path}
    exec(detection, ns)
    assert ns["KAGGLE"]
    monkeypatch.setitem(sys.modules, "google.colab", object())
    exec(detection, ns)
    assert not ns["KAGGLE"]
    monkeypatch.delitem(sys.modules, "google.colab")
    monkeypatch.setenv("COLAB_RELEASE_TAG", "test")
    exec(detection, ns)
    assert not ns["KAGGLE"]


def test_notebook_progress_and_private_errors(tmp_path, capsys):
    import subprocess
    import sys
    import pytest

    source = next("".join(c["source"]) for c in build()["cells"]
                  if c["source"][0].startswith("def run("))
    ns = dict(sys=sys, subprocess=subprocess, OUT=tmp_path, WORK=tmp_path)
    exec(source.split("training_args =")[0], ns)
    package = tmp_path / "src"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "trial.py").write_text(
        "import sys\nprint('Fold 0: 4 train cases')\n"
        "print('private details', file=sys.stderr)\nsys.exit(int(sys.argv[1]))\n"
    )
    ns["run"]("trial", 0)
    with pytest.raises(RuntimeError, match="inspection.log"):
        ns["run"]("trial", 1, private_log="inspection.log")
    output = capsys.readouterr()
    assert output.out == "Fold 0: 4 train cases\n" * 2 and not output.err
    for name in ("trial.log", "inspection.log"):
        assert "private details" in (tmp_path / name).read_text()


def test_colab_download_protects_secrets(monkeypatch):
    import sys
    import traceback
    from textwrap import dedent
    from pathlib import Path
    from types import SimpleNamespace

    import pytest

    data = "".join(build()["cells"][5]["source"])
    loader = data[data.index("    def read_secret"):data.index("    DATA = download()")]

    token = "KGAT_example_for_test"
    secrets = {"custom": token + "\r\n" + token}
    userdata = SimpleNamespace(get=secrets.__getitem__, SecretNotFoundError=KeyError)
    calls = []

    def download(slug):
        calls.append(slug)
        assert env["KAGGLE_API_TOKEN"] == token
        raise ValueError(f"Header failure {token}")

    monkeypatch.setitem(sys.modules, "kagglehub", SimpleNamespace(competition_download=download))
    env = {}
    ns = {"os": SimpleNamespace(environ=env), "Path": Path,
          "userdata": userdata, "TOKEN_SECRET_NAME": "custom"}
    exec(dedent(loader), ns)
    with pytest.raises(RuntimeError, match="Kaggle download failed") as error:
        ns["download"]()
    assert token not in "".join(traceback.format_exception(error.value))
    assert calls == ["pixels-to-prognosis"] and env == {}
    secrets["custom"] = token + " another"
    with pytest.raises(ValueError, match="one value"):
        ns["download"]()
    assert len(calls) == 1 and env == {}
    secrets.clear()
    secrets["KAGGLE_USERNAME"] = "example"
    with pytest.raises(KeyError):
        ns["download"]()
    assert env == {}


def test_kaggle_continuation():
    from scripts.build_kaggle_resume import TARGET as PRIVATE, build_resume

    notebook = json.loads(PRIVATE.read_text(encoding="utf-8"))
    assert notebook == build_resume()
    code = []
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        assert cell["outputs"] == []
        source = "".join(cell["source"])
        if not source.startswith("%%writefile"):
            compile(source, "kaggle_resume", "exec")
            code.append(source)
    last = code[-1]
    assert '"--resume", "--expect-epoch", 12, "--stop-at", 20, "--patience", 3' in last
    assert 'SPLIT_HASH' in last and 'budget.prior' in last
    assert sum(c.count('run("train",') for c in code) == 2  # Inspection and one guarded restart.
    assert "drive.mount" not in "".join(code)
