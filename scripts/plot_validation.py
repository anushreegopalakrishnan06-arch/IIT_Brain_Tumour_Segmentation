"""Render the 20-epoch training gallery figure from aggregate log columns only."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D


def plot(log: Path, output: Path):
    frame = pd.read_csv(log)
    if frame.epoch.tolist() != list(range(1, 21)):
        raise ValueError("Expected 20 ordered epochs from the completed fold 0 run")
    best = frame.sort_values(["val_score_85", "val_score_et"], ascending=False).iloc[0]
    selected = int(best.epoch)
    bg, ink, dim, line = "#0c1b2d", "#f6f9ff", "#b0c4dc", "#30455c"
    sky, mint, gold = "#80b7ff", "#5ee1c6", "#ffd082"
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=bg)

    def label(x, y, s, size=13, color=ink, bold=False, align="left"):
        fig.text(x, y, s, fontsize=size, color=color, weight="bold" if bold else "normal",
                 ha=align, va="center")

    def rule(y):
        fig.add_artist(Line2D([.052, .948], [y, y], transform=fig.transFigure, color=line))

    label(.052, .931, "PIXELS TO PROGNOSIS     /     FOLD 0", 14, mint, True)
    label(.948, .931, "365 training cases     /     92 validation cases", 14, dim, align="right")
    label(.05, .833, f"Epoch {selected} scored highest on the validation set", 31, ink, True)
    rule(.76)
    for x, title, value in [
        (.052, "LOCAL SCORE", f"{best.val_score_85:.3f} / 85"),
        (.272, "MEAN DICE", f"{best.val_dice_mean:.2%}"),
        (.453, "WHOLE TUMOUR", f"{best.val_dice_wt:.3%}"),
        (.635, "TUMOUR CORE", f"{best.val_dice_tc:.3%}"),
        (.802, "ENHANCING TUMOUR", f"{best.val_dice_et:.3%}"),
    ]:
        label(x, .711, title, 11, dim, True)
        label(x, .657, value, 19, ink, True)
    rule(.608)

    def panel(start, title, limits, ticks, series):
        ax = fig.add_axes([start, .187, .376, .295], facecolor=bg)
        label(start - .039, .555, title, 16, ink, True)
        ax.spines[:].set_visible(False)
        ax.set(xlim=(.5, 20.5), ylim=limits, xticks=[1, 4, 8, 12, 16, 20], yticks=ticks)
        ax.tick_params(colors=dim, labelsize=11, length=0, pad=6)
        ax.grid(axis="y", color=line, linewidth=.85)
        ax.set_xlabel("Epoch", fontsize=11, color=dim, labelpad=6)
        ax.axvline(selected, color=dim, linestyle=(0, (2, 3)), lw=1)
        for field, name, color, style in series:
            ax.plot(frame.epoch, frame[field], color=color, label=name, lw=2.45, ls=style)
            ax.scatter(selected, best[field], s=48, color=color, edgecolors=bg, zorder=5)
        ax.legend(loc="center right", bbox_to_anchor=(1.025, 1.245), ncol=len(series),
                  labelcolor=ink, fontsize=11, frameon=False, handlelength=1.65,
                  handletextpad=.48, columnspacing=1.03)

    panel(.092, "Dice + BCE loss", (0, 1.5), [0, .5, 1, 1.5], [
        ("train_loss", "Training", sky, "-"), ("val_loss", "Validation", gold, "--")])
    panel(.568, "Region Dice", (0, 1), [0, .25, .5, .75, 1], [
        ("val_dice_wt", "WT", mint, "-"), ("val_dice_tc", "TC", sky, "-"),
        ("val_dice_et", "ET", gold, "-")])
    rule(.087)
    label(.052, .045, "The dashed vertical line marks the selected checkpoint. Validation used a single view per scan.",
          12.5, dim)
    label(.948, .045, "3D DynUNet", 12.5, mint, True, "right")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.log, args.output)
