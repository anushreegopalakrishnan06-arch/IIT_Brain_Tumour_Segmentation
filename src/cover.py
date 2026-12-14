"""Draw a data-free cover diagram of the residual DynUNet for the media gallery."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon


def draw_cover(path: Path):
    bg, white, muted = "#0c1b2d", "#f6f9ff", "#b0c4dc"
    blue, teal, gold = "#7baeff", "#58dcc9", "#ffd082"
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=bg)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 16), ylim=(0, 9))
    ax.axis("off")

    def text(x, y, s, size, color=white, bold=False, align="left"):
        ax.text(x, y, s, fontsize=size, color=color, weight="bold" if bold else "normal",
                ha=align, va="center")

    text(.8, 8.2, "PIXELS TO PROGNOSIS     /     ROUND 2", 14, teal, True)
    text(.75, 7.32, "Glioma segmentation in 3D", 43, bold=True)
    text(.8, 6.56, "A residual DynUNet learns three nested tumour regions from four MRI scans.", 19, muted)
    ax.plot([.8, 15.2], [6.04, 6.04], color="#324963", lw=1)

    def block(x, y, width, height, color, label):
        ax.add_patch(FancyBboxPatch((x - width/2, y - height/2), width, height,
                                    boxstyle="round,pad=0.02,rounding_size=0.09",
                                    facecolor=color, edgecolor="none", zorder=3))
        text(x, y, label, 13, bg, True, "center")

    text(.8, 5.44, "INPUT", 13, blue, True)
    for i, name in enumerate(("T1", "T1c", "T2", "FLAIR")):
        block(1.54, 4.67 - i * .76, 1.46, .54, blue, name)
    text(7.55, 5.44, "FEATURE CHANNELS", 13, muted, True, "center")
    widths = [32, 64, 128, 256, 320, 256, 128, 64, 32]
    x = [3.23 + 1.085 * i for i in range(9)]
    y = [4.67 - .75 * min(i, 8-i) for i in range(9)]
    for i in range(4):
        ax.plot([x[i], x[8-i]], [y[i]] * 2, color="#617996", ls=(0, (4, 3)), lw=1.4)
    ax.plot(x, y, color=white, lw=2.4)
    for i, width in enumerate(widths):
        block(x[i], y[i], .77, .54, blue if i < 4 else gold if i == 4 else teal, str(width))
    for start, end in [(2.37, 2.78), (12.34, 12.88)]:
        ax.add_patch(Polygon([(start, 4.61), (end-.15, 4.61), (end-.15, 4.53),
                              (end, 4.67), (end-.15, 4.81), (end-.15, 4.73),
                              (start, 4.73)], color=muted))
    text(13.03, 5.44, "OUTPUT", 13, teal, True)
    for i, name in enumerate(("Whole tumour", "Tumour core", "Enhancing tumour")):
        block(14.12, 4.67 - i * .76, 2.45, .54, teal, name)
    ax.plot([.8, 15.2], [1.06, 1.06], color="#324963", lw=1)
    text(.8, .56, "96³ voxel patches     /     Dice + binary cross-entropy     /     Deep supervision", 15, muted)
    text(15.2, .56, "FROM SCRATCH", 13, gold, True, "right")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
