"""Generate a self-contained Colab / Kaggle notebook from the tested repository code."""

import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "notebooks/colab_train_pipeline.ipynb"


def build():
    cells = []

    def cell(source, kind="code"):
        content = dedent(source).strip("\n") + "\n"
        item = dict(cell_type=kind, id=f"p2p-{len(cells):03d}", metadata={},
                    source=content.splitlines(keepends=True))
        if kind == "code":
            item.update(execution_count=None, outputs=[])
        cells.append(item)

    def heading(text):
        cell(text, "markdown")

    heading("""
    # Pixels to Prognosis
    **Round 2 · Glioma Segmentation**  |  One T4 · random initialization · official inputs only

    1. Accept the [competition rules](https://www.kaggle.com/competitions/pixels-to-prognosis/rules).
    2. In Colab, choose **Runtime → Change runtime type → T4 GPU**. Set a private Colab
       secret named `KAGGLE_API_TOKEN` from Kaggle Settings and enable notebook access.
       Legacy `KAGGLE_USERNAME` and `KAGGLE_KEY` secrets also work. Authorize Drive for checkpoints.
    3. On Kaggle, attach the competition input and use one T4. Enable package installation.
       Only the first GPU is visible to the training process. Use a private session for development.
    4. Run in order. This notebook contains the complete source and never clones a changing branch.
       Training runs until the 8.5-hour target or the epoch limit. Use **Run all** only for a real run.
       Do not start a second run to publish the notebook. Clear outputs before making code public.

    Every case has four aligned modalities. The network estimates whole tumour, core, and enhancing tumour.
    Training and validation use one fixed fold. Test masks are restored to the original voxel grid.
    """)
    cell("""
    import os, sys, subprocess
    from pathlib import Path

    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    # Colab can also mount /kaggle/input, so identify the active kernel first.
    COLAB = "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ
    KAGGLE = not COLAB and Path("/kaggle/input").is_dir()
    WORK = Path("/kaggle/temp/pixels" if KAGGLE else "/content/pixels")
    WORK.mkdir(parents=True, exist_ok=True)
    os.chdir(WORK)
    for folder in ("configs", "src/data", "src/losses", "src/metrics", "src/models", "src/utils"):
        Path(folder).mkdir(parents=True, exist_ok=True)
    # Leave unset on the first run and on normal resumes.
    # After a hard disconnect enter TOTAL hours used, including unlogged time, once.
    PRIOR_GPU_HOURS = None
    # Colab secret NAME only. Never put a credential in a notebook cell.
    TOKEN_SECRET_NAME = "KAGGLE_API_TOKEN"
    """)
    cell("%%writefile requirements.txt\n" + (ROOT / "requirements.txt").read_text())
    cell("""
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
    import torch
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0).split():
        raise RuntimeError("Select a T4 GPU before running this notebook")
    print(torch.__version__, torch.cuda.get_device_name(0))
    """)
    heading("""
    ## Official input and private checkpoint storage
    The Kaggle download is kept on the Colab VM. Only the private run directory and final outputs
    go to Drive. In Kaggle, temporary storage disappears when the session ends.
    """)
    cell("""
    if KAGGLE:
        locations = [Path("/kaggle/input/competitions/pixels-to-prognosis"),
                     Path("/kaggle/input/pixels-to-prognosis")]
        DATA = next((p for p in locations if p.is_dir()), None)
        if DATA is None:
            raise FileNotFoundError("Attach the Pixels to Prognosis competition under Input")
        OUT = WORK / "private"
        EXPORT = Path("/kaggle/working")
    else:
        from google.colab import drive, userdata
        drive.mount("/content/drive")
        OUT = Path("/content/drive/MyDrive/PixelsToPrognosis_T4/private")
        EXPORT = OUT.parent / "export"

        def read_secret(name):
            parts = set(userdata.get(name).split())
            if len(parts) != 1:
                raise ValueError(f"Store one value in Colab Secrets for {name}.")
            value = parts.pop()
            if not value.isascii() or not value.isprintable():
                raise ValueError(f"Check the format of {name} in Colab Secrets.")
            return value

        def download():
            try:
                try:
                    token = read_secret(TOKEN_SECRET_NAME)
                except userdata.SecretNotFoundError:
                    os.environ["KAGGLE_USERNAME"] = read_secret("KAGGLE_USERNAME")
                    os.environ["KAGGLE_KEY"] = read_secret("KAGGLE_KEY")
                else:
                    if not token.startswith("KGAT_"):
                        raise ValueError("Expected a Kaggle API token. Check the selected secret.")
                    os.environ["KAGGLE_API_TOKEN"] = token
                try:
                    import kagglehub
                    return Path(kagglehub.competition_download("pixels-to-prognosis"))
                except Exception as exc:
                    # HTTP exception messages can echo Authorization headers.
                    status = getattr(getattr(exc, "response", None), "status_code", None)
                    code = status if isinstance(status, int) else "unknown"
                    raise RuntimeError(f"Kaggle download failed ({type(exc).__name__}, HTTP {code}). "
                                       "Check notebook access, credentials and competition rules.") from None
            finally:
                for name in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
                    os.environ.pop(name, None)

        DATA = download()
    OUT.mkdir(parents=True, exist_ok=True)
    EXPORT.mkdir(parents=True, exist_ok=True)
    EXP = OUT / "dynunet_regions_fold0"
    CONFIG = "configs/dynunet_regions.yaml"
    print("Private run directory", OUT)
    """)
    heading("""
    ## Pipeline source
    These cells recreate the configuration, preprocessing, loss, architectures, scoring,
    training loop, evaluation, inference and packaging code on the temporary disk.
    """)
    files = sorted((ROOT / "configs").glob("*.yaml")) + sorted((ROOT / "src").rglob("*.py"))
    for path in files:
        cell(f"%%writefile {path.relative_to(ROOT)}\n" + path.read_text(encoding="utf-8"))
    heading("""
    ## Check inputs and create the split
    Check the official 457 training cases and 115 test IDs before committing training time.
    Keep the split and the diagnostic log private.
    """)
    cell("""
    def run(module, *args, private_log=None):
        import time
        cmd = [sys.executable, "-u", "-m", "src." + module, *map(str, args)]
        log = OUT / (private_log or (module + ".log"))
        progress = ("Epoch ", "Checking input geometry", "Scanning training masks", "Inferring ", "Fold ",
                    "Saved new best model", "Early stopping", "Training time limit", "Resumed from ", "Discovered ")
        last = -float("inf")
        with log.open("a", encoding="utf-8") as stream, subprocess.Popen(
            cmd, cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
        ) as process:
            try:
                for line in process.stdout:
                    stream.write(line)
                    message = line.strip()
                    if not message.startswith(progress):
                        continue
                    now = time.monotonic()
                    if "%|" not in message or now - last >= 60:
                        print(message, flush=True)
                        stream.flush()
                        last = now
                if process.wait():
                    raise RuntimeError(f"{module} failed. Check the private log {log.name}.")
            except BaseException:
                if process.poll() is None:
                    import signal
                    process.send_signal(signal.SIGINT)
                raise

    training_args = ["--config", CONFIG, "--data-root", DATA, "--output-dir", OUT]
    run("train", *training_args, "--inspect-only", private_log="inspection.log")
    print("Input checks complete")
    """)
    heading("""
    ## Train or resume
    Run one trainer at a time. On a normal resume, Drive restores the last completed epoch and session
    totals. After a hard interruption verify the old session has stopped. Before running the trainer,
    preview a recovery in a separate cell with `from src.recover import recover` and
    `recover(EXP, stopped_by=stop_utc)`. Supply the verified shutdown upper bound as an ISO UTC string.
    Review the preview and repeat with `confirmed_stopped=True` to archive the marker and include
    unfinished work in the budget. Leave `PRIOR_GPU_HOURS` unset after recovery. Keep a separate
    runtime record. The timer cannot interrupt an active GPU operation.
    """)
    cell("""
    prior = [] if PRIOR_GPU_HOURS is None else ["--prior-gpu-hours", PRIOR_GPU_HOURS]
    run("train", *training_args, "--resume", *prior)
    """)
    heading("""
    ## Evaluate the selected checkpoint
    Run these cells independently after training. The local score uses the supplied 85-point
    segmentation rubric. Review the weakest cases privately in `eval/val_case_metrics.csv`.
    """)
    cell("""
    import pandas as pd
    from IPython.display import display, Image
    BEST = EXP / "best_model.pt"
    run("evaluate", "--checkpoint", BEST, "--data-root", DATA, "--splits-csv", OUT / "splits.csv",
        "--output-dir", EXP / "eval", private_log="evaluation.log")
    display(pd.read_csv(EXP / "eval/validation_summary.csv").T)
    run("visualize", "--epochs-csv", EXP / "epochs.csv", "--out-dir", EXPORT / "media")
    display(Image(filename=str(EXPORT / "media/training_curves.png")))
    """)
    heading("""
    ## Predict the test masks and validate the ZIP
    Each archive entry is decoded and checked against its input scan. Inference runtime is logged separately.
    """)
    cell("""
    run("infer", "--checkpoints", BEST, "--data-root", DATA, "--output-dir", OUT / "submission")
    """)
    heading("""
    ## Prepare the Kaggle Dataset
    Upload only the new **dataset** folder as model outputs. Attach the public notebook, public GitHub
    link, cover and curves to the writeup. Never upload the private directory, scans, training masks or caches.
    Choose **Round 2 · Glioma Segmentation** and submit one writeup within 2,000 words.
    """)
    cell("""
    run("bundle", "--data-root", DATA, "--run", EXP, "--destination", EXPORT / "dataset")
    print("Kaggle Dataset files", sorted(p.name for p in (EXPORT / "dataset").iterdir()))
    """)
    heading("""
    ## Generate the technical writeup
    This draft uses measured validation results and timings. Check all session records and
    review the failure analysis before publication. No patient identifiers are included.
    """)
    cell("""
    run("writeup", "--run", EXP, "--dataset", EXPORT / "dataset", "--output", EXPORT / "writeup.md")
    from IPython.display import Markdown
    display(Markdown((EXPORT / "writeup.md").read_text()))
    """)
    return dict(nbformat=4, nbformat_minor=5, cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"gpuType": "T4"},
    })


if __name__ == "__main__":
    TARGET.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
