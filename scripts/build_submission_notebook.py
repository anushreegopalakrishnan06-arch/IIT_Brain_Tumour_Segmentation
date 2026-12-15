"""Build a credentials-free Kaggle notebook with an inexpensive default review mode."""

import json
from textwrap import dedent

from scripts.build_notebook import ROOT, build

TARGET = ROOT / "notebooks/kaggle_submission.ipynb"


def build_submission():
    base = build()
    cells = base["cells"]
    source = [c for c in cells if c["source"][0].startswith("%%writefile ")]
    wrapper = next("".join(c["source"]) for c in cells if c["source"][0].startswith("def run("))
    wrapper = wrapper.split("training_args =", 1)[0]
    base["metadata"].pop("colab", None)
    base["metadata"].pop("accelerator", None)
    base["cells"] = []

    def add(code, kind="code"):
        cell = dict(cell_type=kind, id=f"glioma-{len(base['cells']):02d}", metadata={},
                    source=(dedent(code).strip("\n") + "\n").splitlines(keepends=True))
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        base["cells"].append(cell)

    def heading(code):
        add(code, "markdown")

    heading("""
    # Pixels to Prognosis · 3D glioma segmentation
    **Round 2 • Residual DynUNet • Four MRI modalities • Three nested regions**

    We stack T1, T1c, T2 and FLAIR. The model predicts whole tumour (WT), tumour core
    (TC) and enhancing tumour (ET). Gaussian sliding windows combine overlapping patches.
    Postprocessing enforces ET ⊆ TC ⊆ WT before restoring the original NIfTI geometry.

    ## How to run
    Leave `MODE` set to `review` to check the embedded source in a CPU notebook with
    no inputs, credentials or internet. A private copy can run the following modes
    on one T4 with package installation enabled and the official competition input attached.

    * **predict** requires the final model output dataset. Set `WEIGHTS` to its trusted
      `best_model.pt` or leave it empty to detect a single checkpoint. This validates
      the test archive against the manifest and original scans.
    * **reproduce** trains a new model from scratch. Only select it for an authorized
      reproduction with a fresh session and sufficient GPU budget. It also evaluates
      the selected checkpoint and runs inference. No pretrained model is used.

    Keep inputs and outputs of private executions separate from this source notebook.
    """)
    add("""
    MODE = "review"    # review, predict, reproduce
    WEIGHTS = ""       # optional path in a private prediction session
    """)
    heading("""
    ## Workspace
    Source files and temporary data stay outside the saved output folder. A fresh
    directory for each execution keeps prior checkpoints out of reproduction runs.
    """)
    add("""
    import os, sys, subprocess, tempfile
    from pathlib import Path

    if MODE not in {"review", "predict", "reproduce"}:
        raise ValueError("Unknown execution mode")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ["MPLBACKEND"] = "Agg"
    WORK = Path(tempfile.mkdtemp(prefix="glioma-", dir="/tmp"))
    OUT = WORK / "private"
    EXP = OUT / "dynunet_regions_fold0"
    CONFIG = "configs/dynunet_regions.yaml"
    os.chdir(WORK)
    for folder in ("configs", "src/data", "src/losses", "src/metrics", "src/models", "src/utils", "private"):
        Path(folder).mkdir(parents=True, exist_ok=True)
    """)
    headings = {
        "requirements.txt": "Dependencies and model configurations",
        "src/__init__.py": "Output packaging and cover",
        "src/data/__init__.py": "Input checks, folds, cropping, normalization and augmentation",
        "src/evaluate.py": "Validation and full-volume test prediction",
        "src/losses/__init__.py": "Deep supervision and regional scoring",
        "src/models/__init__.py": "Model architecture and mask postprocessing",
        "src/recover.py": "Session recovery, archive checks and training",
        "src/utils/__init__.py": "GPU timing and session records",
        "src/visualize.py": "Figures and reporting",
    }
    for cell in source:
        name = cell["source"][0].split()[1]
        if name in headings:
            heading("## " + headings[name])
        add("".join(cell["source"]))
    heading("""
    ## Check the source and prepare the runtime
    Only the two computation modes install dependencies or open competition inputs.
    """)
    add(wrapper)
    add("""
    modules = sorted(Path("src").rglob("*.py"))
    for path in modules:
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
    if MODE == "review":
        print("Checked", len(modules), "Python modules. Training and inference are disabled.")
    else:
        INPUT = Path("/kaggle/input")
        DATA = next((p for p in (INPUT / "competitions/pixels-to-prognosis", INPUT / "pixels-to-prognosis")
                     if p.is_dir()), None)
        if DATA is None:
            raise FileNotFoundError("Attach the competition input")
        EXPORT = Path("/kaggle/working/verified_predictions")
        if EXPORT.exists():
            raise FileExistsError("Preserve the prior output and start a fresh session")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
        import torch
        if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name(0).split():
            raise RuntimeError("Select a T4 and restart the session")
    """)
    heading("""
    ## Reproduce the checkpoint selection
    We used fold 0 with 365 training cases and 92 validation cases. The optimizer
    followed a 180-epoch schedule, with a planned stop at 20 for this run. We recovered
    the first session from epoch 12. The commands below reproduce the same boundary
    without simulating a disconnection. Partial epoch updates were discarded and the
    time spent on them was included in the original session log.

    | Epoch | WT Dice | TC Dice | ET Dice | Mean Dice | Local score / 85 |
    |---|---|---|---|---|---|
    | 12 | 0.87672 | 0.81501 | 0.77174 | 0.82116 | 69.420 |
    | **19** | **0.89335** | **0.83464** | **0.80489** | **0.84429** | **71.971** |
    | 20 | 0.89448 | 0.82747 | 0.79433 | 0.83876 | 71.288 |

    These are held-out validation measurements before flip averaging. Although loss
    fell at epoch 20, overlap declined for TC and ET. Epoch 19 had the highest local
    score. The same fold informed selection, so these estimates may be optimistic.
    Exact training results can vary with hardware and augmentation randomness.
    """)
    add("""
    if MODE == "reproduce":
        args = ["--config", CONFIG, "--data-root", DATA, "--output-dir", OUT]
        run("train", *args, "--inspect-only")
        run("train", *args, "--stop-at", 12)
        run("train", *args, "--resume", "--expect-epoch", 12, "--stop-at", 20, "--patience", 3)
        BEST = EXP / "best_model.pt"
        run("evaluate", "--checkpoint", BEST, "--data-root", DATA,
            "--splits-csv", OUT / "splits.csv", "--output-dir", EXP / "eval")
    elif MODE == "predict":
        candidates = [Path(WEIGHTS)] if WEIGHTS else list(INPUT.rglob("best_model.pt"))
        if len(candidates) != 1 or not candidates[0].is_file():
            raise ValueError("Set WEIGHTS to the single trusted checkpoint")
        BEST = candidates[0]
    """)
    heading("""
    ## Generate test masks
    Average identity and three single-axis flips. Check all 115 masks against the
    original grid, affine, orientation, integer labels and exact manifest names.
    Copy only the checked archive and its timing record into the private output.
    """)
    add("""
    if MODE in {"predict", "reproduce"}:
        import csv, shutil
        submission = OUT / "submission"
        run("infer", "--checkpoints", BEST, "--data-root", DATA, "--output-dir", submission)
        with (submission / "inference.csv").open() as f:
            timing = next(csv.DictReader(f))
        if int(timing["cases"]) != 115 or not 0 < float(timing["duration_sec"]) <= 3600:
            raise ValueError("Check the test case count and inference time limit")
        EXPORT.mkdir()
        for name in ("predictions.zip", "inference.csv"):
            shutil.copyfile(submission / name, EXPORT / name)
        print("Verified 115 masks in", timing["duration_sec"], "seconds")
    """)
    return base


if __name__ == "__main__":
    TARGET.write_text(json.dumps(build_submission(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
