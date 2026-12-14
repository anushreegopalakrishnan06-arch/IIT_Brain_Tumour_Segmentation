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
