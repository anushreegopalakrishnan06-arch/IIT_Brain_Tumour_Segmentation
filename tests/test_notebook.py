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
