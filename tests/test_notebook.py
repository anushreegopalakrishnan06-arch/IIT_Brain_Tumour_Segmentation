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
