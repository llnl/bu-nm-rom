"""Compare inlet wall motion using the existing network trajectories."""

import json

import numpy as np
from matplotlib.lines import Line2D
from PIL import Image

from benchmark import OUT
from fsi import elements
from render import INK, RED, TEAL, encode, plt, trace

MAG = 10
BLUE = "#2164a3"
RADIUS = 0.5


def main():
    report = json.loads((OUT / "results.json").read_text())
    w = elements(report["n"], report["dt"], report["nu"], ["tube"])["tube"]
    target = OUT / "wall"
    frames = target / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    with np.load(OUT / "uniform.npz") as ref, np.load(OUT / "localized.npz") as data:
        time = data["times"][-41:]
        disp = [
            src[k][-41:, : w.length]
            for src, k in [(ref, "D"), (data, "D"), (data, "d")]
        ]
    means = [trace(w, {"d": u}, "d") / RADIUS * 100 for u in disp]
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor="#f6f9fc")
    fig.text(
        0.05,
        0.918,
        "How a stiff section changes vessel wall motion",
        size=26,
        weight="bold",
    )
    fig.text(
        0.05,
        0.864,
        "Inlet vessel   /   Same pressure pulse in both networks   /   Wall displacement magnified 10×",
        size=16,
    )
    clock = fig.text(0.945, 0.921, "", size=20, ha="right", weight="bold", color=TEAL)
    ax = fig.add_axes(
        [0.055, 0.408, 0.89, 0.375], xlim=(-0.04, 3.04), ylim=(-1.04, 1.04)
    )
    ax.axis("off")
    ax.axhspan(-0.5, 0.5, color="#e3edf4")
    ax.axvspan(1.13, 1.71, color="#f4bd69", alpha=0.24)
    ax.text(
        1.42,
        0.937,
        "Stiffness peaks at 3×",
        ha="center",
        size=14,
        color="#99411e",
        weight="bold",
    )
    ax.annotate(
        "Flow",
        (0.51, 0),
        (0.19, 0),
        arrowprops={"arrowstyle": "->", "lw": 2, "color": INK},
        size=16,
        va="center",
    )
    ax.text(
        1.42,
        0,
        "Measurement region",
        ha="center",
        va="center",
        size=13,
        color="#844011",
    )
    ax.text(2.95, 0, "To first bifurcation", ha="right", va="center", size=13)
    sides = []
    for sign in [1, -1]:
        ids = np.where(sign * w.xy[:, 1] > 0)[0]
        ids = ids[np.argsort(w.xy[ids, 0])]
        x = np.r_[0, w.xy[ids, 0], 3]
        coords = [
            sign * (RADIUS + MAG * np.pad(d[:, ids], ((0, 0), (1, 1)))) for d in disp
        ]
        ax.plot([0, 3], [sign * 0.5] * 2, "--", color="#64788b", lw=1.7)
        ax.plot([0, 3], [sign * 0.5] * 2, "o", color=INK, ms=5, zorder=6)
        lines = [
            ax.plot(x, y[0], color=c, lw=3.7)[0]
            for y, c in zip(coords[:2], [BLUE, RED])
        ]
        lines.append(
            ax.plot(
                x,
                coords[2][0],
                ls="none",
                marker="o",
                markevery=2,
                ms=6,
                mec=TEAL,
                mew=1.7,
                mfc="white",
            )[0]
        )
        sides.append((x, coords, lines))
    ax.legend(
        [Line2D([], [], ls="--", color="#64788b"), *sides[0][2]],
        ["Undeformed wall", "Uniform FEM", "Stiffened FEM", "Stiffened DD-FEM"],
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        frameon=False,
        fontsize=14,
    )
    chart = fig.add_axes([0.075, 0.095, 0.532, 0.245])
    chart.plot(time, means[0], color=BLUE, lw=3)
    chart.plot(time, means[1], color=RED, lw=3)
    chart.plot(time, means[2], "o", mfc="white", mec=TEAL, ms=5, mew=1.3)
    chart.spines[:].set_visible(False)
    chart.grid(axis="y", alpha=0.18)
    chart.set(
        xlim=(time[0], time[-1]),
        ylim=(0, 7.2),
        xlabel="Dimensionless time",
        ylabel="Displacement / radius (%)",
    )
    chart.set_title(
        "Mean wall displacement in the shaded region", weight="bold", size=15, pad=10
    )
    cursor = chart.axvline(time[0], color=INK, lw=1.6)
    dots = [chart.plot([], [], "o", ms=9, color=c)[0] for c in (BLUE, RED)]
    fig.text(0.655, 0.34, "Actual motion as a share of radius", size=15, weight="bold")
    values = []
    for j, (label, c) in enumerate(
        zip(["Uniform FEM", "Stiffened FEM", "Stiffened DD-FEM"], [BLUE, RED, TEAL])
    ):
        y = 0.27 - 0.06 * j
        fig.text(0.655, y, label, size=15, color=c)
        values.append(
            fig.text(0.937, y, "", ha="right", size=18, weight="bold", color=c)
        )
    cases = report["cases"]
    drop = (
        1
        - cases["localized"]["full"]["peak_segment_displacement"]
        / cases["uniform"]["full"]["peak_segment_displacement"]
    )
    fig.text(
        0.655, 0.077, f"{drop:.1%} lower peak displacement", size=16, weight="bold"
    )
    images = []
    for i, t in enumerate(time):
        clock.set_text(f"t = {t:.2f}")
        cursor.set_xdata([t, t])
        for j, val in enumerate(values):
            val.set_text(f"{means[j][i]:.2f}%")
        for dot, y in zip(dots, means):
            dot.set_data([t], [y[i]])
        for x, coords, lines in sides:
            for line, y in zip(lines, coords):
                line.set_ydata(y[i])
        fig.canvas.draw()
        im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        im.save(frames / f"{i:03d}.png")
        if i == np.argmax(means[0]):
            im.save(target / "peak.png")
        images.append(
            im.resize((1120, 630), Image.Resampling.LANCZOS).quantize(
                240, dither=Image.Dither.NONE
            )
        )
    encode(images, target)


if __name__ == "__main__":
    main()
