"""Regenerate the patch geometry figure from the local donor and saved modes."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.patches import Rectangle

mpl.use("Agg")
import matplotlib.pyplot as plt

if __package__:
    from .training import DX, STEPS, TRAIN, donor
else:
    from training import DX, STEPS, TRAIN, donor

OUT = Path(__file__).resolve().parent / "results"
INK, MUTED, GRID = "#122D46", "#36536B", "#CDDCE4"
COLORS = {4: "#006F75", 8: "#3759A1", 16: "#923F74"}
TINT = {4: "#DDF3EF", 8: "#E4ECFD", 16: "#F8E6F0"}


def draw():
    """Display one donor and all six layouts on the 64 by 64 cell benchmark."""
    w, h = 1460, 880
    fig = plt.figure(figsize=(w / 100, h / 100), facecolor="white")

    def label(x, y, text, size=12, color=INK, center=False, bold=False):
        fig.text(
            x / w,
            1 - y / h,
            text,
            fontsize=size,
            ha="center" if center else "left",
            va="center",
            color=color,
            weight="bold" if bold else "normal",
        )

    def axes(x, y, width, height=None):
        height = height or width
        ax = fig.add_axes([x / w, 1 - (y + height) / h, width / w, height / h])
        ax.set_axis_off()
        return ax

    def rule(x, y, x2, y2):
        fig.add_artist(
            mpl.lines.Line2D(
                [x / w, x2 / w],
                [1 - y / h, 1 - y2 / h],
                lw=1,
                transform=fig.transFigure,
                color=GRID,
            )
        )

    def tile(ax, a, b, size, edge, fill="none", width=1):
        ax.add_patch(
            Rectangle((a, b), size, size, fc=fill, ec=edge, lw=width, clip_on=False)
        )

    label(33, 35, "Local patch bases and global joint LSPG", 22, bold=True)
    label(1010, 36, "Passive tracer   /   0.125 m cells", 14, MUTED)
    rule(33, 68, 1427, 68)
    rule(423, 91, 423, 468)
    rule(956, 91, 956, 468)
    label(33, 102, "1   Solve on a local donor", 16, bold=True)
    label(33, 135, "6 m square   ·   periodic in x", 13, MUTED)
    step = 2
    source = donor(TRAIN[0])[step]
    patch = {4: (24, 16), 8: (16, 24), 16: (32, 16)}
    ax = axes(45, 165, 254)
    ax.imshow(
        source.T,
        origin="lower",
        extent=(0, 48, 0, 48),
        cmap="viridis",
        interpolation="nearest",
    )
    for b, (i, j) in patch.items():
        tile(ax, i, j, b, "white", width=4)
        tile(ax, i, j, b, COLORS[b], width=2)
    for x in (4, 44):
        ax.annotate(
            "",
            (x + 4, 40),
            (x - 4, 40),
            arrowprops={
                "arrowstyle": "->",
                "color": "white",
                "linewidth": 1.8,
            },
            annotation_clip=False,
        )
    wind = axes(307, 165, 96, 254)
    wind.set(xlim=(0, 1.1), ylim=(0, 48))
    for z in np.arange(0.5, 48, 5):
        speed = np.log1p(z * DX / 0.1) / np.log1p(6 / 0.1)
        wind.annotate(
            "",
            (speed, z),
            (0, z),
            arrowprops={"arrowstyle": "->", "color": INK, "lw": 1.5},
        )
    label(33, 450, f"Step {STEPS[step]}   ·   prescribed log wind →", 12, MUTED)

    label(445, 102, "2   Form local linear bases", 16, bold=True)
    for x, title in [(504, "Patch"), (635, "Tracer"), (757, "POD"), (879, "Legendre")]:
        label(x, 142, title, 12, center=True, bold=True)
    with np.load(OUT / "training/bases.npz", allow_pickle=False) as archive:
        for y, (b, (i, j)) in zip((166, 255, 344), patch.items(), strict=True):
            label(504, y + 24, f"{b} × {b}", 14, COLORS[b], True, True)
            label(504, y + 49, f"{b * DX:g} m", 12, MUTED, True)
            for x, kind in [(635, None), (757, "pod"), (879, "modal")]:
                ax = axes(x - 36, y, 72)
                field = (
                    source[i : i + b, j : j + b]
                    if not kind
                    else archive[f"{kind}_{b}_{b}"][:, 1].reshape(b, b)
                )
                span = abs(field).max()
                lo, hi = (-span, span) if kind else (source.min(), source.max())
                ax.imshow(
                    field.T,
                    origin="lower",
                    extent=(0, b, 0, b),
                    interpolation="nearest",
                    cmap="RdBu_r" if kind else "viridis",
                    vmin=lo,
                    vmax=hi,
                )
                ax.vlines(range(1, b), 0, b, color="white", lw=0.4, alpha=0.5)
                ax.hlines(range(1, b), 0, b, color="white", lw=0.4, alpha=0.5)
                tile(ax, 0, 0, b, COLORS[b], width=1.6)
    label(445, 450, "Each basis starts with the mean. Mode 2 is shown.", 12, MUTED)

    label(981, 102, "3   Couple adjacent patches", 16, bold=True)
    label(981, 135, "One x face   ·   positive wind →", 13, MUTED)
    ax = axes(1003, 164, 388, 194)
    ax.set(xlim=(0, 8), ylim=(0, 4))
    for i in range(8):
        for j in range(4):
            color = "#CDF1EC" if i < 4 else "#E0EAF6"
            if j == 2 and i in (2, 3, 4):
                color = "#FFE4A0"
            tile(ax, i, j, 1, "white", color, 1.5)
    for x in (0, 4):
        tile(ax, x, 0, 4, INK, width=1.1)
    ax.axvline(4, color="#BC5D05", lw=3.5)
    for i, t in [(2, "i−1"), (3, "i"), (4, "i+1")]:
        ax.text(i + 0.5, 2.5, t, ha="center", va="center", color=INK, fontsize=13)
    ax.annotate(
        "",
        (5.3, 1.5),
        (2.7, 1.5),
        arrowprops={"arrowstyle": "->", "lw": 2.7, "color": INK},
    )
    label(981, 392, "Three cell values set the shared flux.", 12.5, bold=True)
    label(981, 423, "Project the complete RK3 update onto", 12.5, MUTED)
    label(981, 449, "the assembled patch basis.", 12.5, MUTED)
    rule(33, 480, 1427, 480)

    label(33, 511, "4   Assemble and solve on the 8 m square", 16, bold=True)
    label(33, 545, "Uniform patch sizes", 13, MUTED)
    label(766, 545, "Smaller patches below 4 m   ·   no vertical transport", 13, MUTED)
    rule(719, 536, 719, 852)
    for x, (bottom, top) in zip(
        (40, 270, 500, 766, 996, 1226),
        [(4, 4), (8, 8), (16, 16), (4, 8), (4, 16), (8, 16)],
        strict=True,
    ):
        ax = axes(x, 570, 190)
        ax.set(xlim=(0, 64), ylim=(0, 64))
        count = 0
        for offset, b in [(0, bottom), (32, top)]:
            for i in range(0, 64, b):
                for j in range(offset, offset + 32, b):
                    tile(ax, i, j, b, COLORS[b], TINT[b], 0.64)
                    count += 1
        if bottom != top:
            ax.axhline(32, color=INK, lw=2)
        name = (
            f"{bottom} × {bottom}" if bottom == top else f"{bottom} below / {top} above"
        )
        label(x + 95, 786, name, 12, center=True, bold=True)
        label(x + 95, 813, f"{count} patches", 12, MUTED, True)
    label(
        33,
        853,
        "Side lengths are in cells. Each square owns its cells, and the left and right edges connect periodically.",
        12,
        MUTED,
    )
    fig.savefig(OUT / "patches.png", dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    draw()
