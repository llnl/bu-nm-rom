"""Render the current Sod comparison or the original POD training demonstration."""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image

from benchmark import ROOT
from shock_tube import exact, local_runs, sod_waves

INK = "#162e42"
BLUE = "#235aa1"
RED = "#c64926"
GREEN = "#1b7c65"
GRAY = "#526675"
BACKGROUND = "#f7f9fa"
plt.rcParams.update(
    {
        "font.size": 12,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "axes.titlecolor": INK,
        "axes.edgecolor": "#aec0c8",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "DejaVu Sans",
    }
)


def training_plot(library, m, folder):
    fig = plt.figure(figsize=(12.8, 5.8), facecolor=BACKGROUND)
    fig.text(0.055, 0.91, "Where the local basis comes from", size=23, weight="bold")
    fig.text(
        0.055,
        0.842,
        "One of 16 short training tubes  /  The two middle sections supply snapshots  /  One basis serves all 32 sections of the test tube",
        size=12,
    )
    left = fig.add_axes([0.066, 0.20, 0.41, 0.52])
    w = m["width"]
    x = (np.arange(4 * w) + 0.5) / w
    colors = ["#a1abb5", BLUE, GREEN, RED]
    for k, step, q, _ in local_runs(w, 1, m["training_seed"]):
        if step in (0, w, 2 * w, 4 * w):
            left.plot(
                x,
                q[:, 0],
                label=f"{step} steps",
                color=colors[(0, w, 2 * w, 4 * w).index(step)],
                lw=2.4,
            )
    left.axvspan(1, 3, color=GREEN, alpha=0.09)
    for loc in (1, 2, 3):
        left.axvline(loc, color=GRAY, lw=0.8, alpha=0.5)
    left.set(
        xlim=(0, 4),
        xlabel="Distance in section lengths",
        ylabel="Density",
        title="Local full-order trajectories",
    )
    left.legend(frameon=False, fontsize=10, ncol=2)
    ax = fig.add_axes([0.563, 0.20, 0.40, 0.52])
    x = (np.arange(w) + 0.5) / w
    for j, c in enumerate((INK, BLUE, GREEN, RED)):
        ax.plot(x, library["basis"][:, j], lw=2.1, label=f"Mode {j + 1}", color=c)
    ids = library["ids"]
    ax.plot(
        (ids + 1) / w,
        [0.035] * len(ids),
        "|",
        color=INK,
        ms=12,
        transform=ax.get_xaxis_transform(),
    )
    ax.set(
        xlim=(0, 1),
        xlabel="Position in the reference section",
        ylabel="Mode value",
        title="First four of ten spatial modes",
    )
    ax.legend(frameon=False, fontsize=10, ncol=2)
    fig.text(0.563, 0.054, "Tick marks show the 17 sampled interior faces.", size=11)
    fig.savefig(folder / "local-training.png", dpi=135)
    plt.close(fig)


def comparison(data, m, folder):
    x, time = data["x"], data["t"]
    full, dd = data["full"], data["reduced"]
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BACKGROUND)
    fig.text(0.055, 0.929, "Sod shock tube", fontsize=25, weight="bold")
    fig.text(
        0.055,
        0.871,
        "1D compressible Euler   /   32 sections   /   4,096 fine cells   /   10 local modes per conserved field",
        size=13,
    )
    timer = fig.text(0.957, 0.931, "", ha="right", size=20, color=GREEN, weight="bold")
    handles = [
        Line2D([], [], color=c, lw=w, ls=ls, label=label)
        for c, w, ls, label in [
            (INK, 1.6, "--", "Exact Riemann"),
            (BLUE, 3.8, "-", "Full DG"),
            (RED, 1.5, "-", "Hyper-reduced DD-FEM"),
        ]
    ]
    fig.legend(
        handles=handles,
        ncol=3,
        bbox_to_anchor=(0.052, 0.845),
        loc="upper left",
        frameon=False,
    )
    boxes = [
        (0.07, 0.48, 0.52, 0.24),
        (0.685, 0.48, 0.268, 0.24),
        (0.07, 0.125, 0.40, 0.23),
        (0.552, 0.125, 0.40, 0.23),
    ]
    head, tail, contact, shock = sod_waves()[2]
    plots = []
    for j, (box, title, field) in enumerate(
        zip(
            boxes,
            ["Density", "Contact detail · density", "Velocity", "Pressure"],
            [0, 0, 1, 2],
        )
    ):
        ax = fig.add_axes(box, facecolor="white")
        ax.set_title(title, loc="left", weight="bold", size=15)
        ax.set_xlim(0, 1)
        ax.set_ylim(*[(-0.01, 1.10), (0.19, 0.48), (-0.11, 1.08), (0.02, 1.1)][j])
        if j >= 2:
            ax.set_xlabel("Tube position")
        ax.grid(axis="y", alpha=0.18)
        if j != 1:
            for v in np.linspace(0, 1, 33)[1:-1]:
                ax.axvline(v, color="#879da7", lw=0.5, alpha=0.20, zorder=0)
        lines = [
            ax.plot([], [], color=c, lw=w, ls=ls)[0]
            for c, w, ls in [(BLUE, 3.6, "-"), (RED, 1.55, "-"), (INK, 1.0, "--")]
        ]
        plots.append((ax, field, lines))
    density = plots[0][0]
    annotations = [
        density.text(
            0,
            0,
            label,
            color=c,
            ha="center",
            va="bottom",
            fontsize=10,
            weight="bold",
            bbox={"facecolor": "white", "alpha": 0.83, "edgecolor": "none", "pad": 1},
        )
        for label, c in [("Rarefaction", GREEN), ("Contact", INK), ("Shock", RED)]
    ]
    detail_line = plots[1][0].axvline(0.5, color=GRAY, ls=":", lw=0.9)
    speed = m["measurements"]["dd_larger_step"]["speedup"]
    fig.text(
        0.067,
        0.028,
        f"DD-FEM uses 720 time steps and full DG uses 2,160. Measured online speedup {speed:.2f}×. Vertical guides mark section boundaries.",
        size=11,
        color=GRAY,
    )
    images = []
    for i, t in enumerate(time):
        analytic = exact(x, t)
        timer.set_text(f"t = {t:.3f}")
        xc = 0.5 + contact * t
        plots[1][0].set_xlim(xc - 0.022, xc + 0.022)
        plots[1][0].set_ylim((0.18, 0.49) if t > 0.025 else (0.04, 1.08))
        detail_line.set_xdata([xc, xc])
        for ax, col, lines in plots:
            for line, field in zip(lines, [full[i], dd[i], analytic]):
                line.set_data(x, field[:, col])
        for text, s, y in zip(
            annotations, [(head + tail) / 2, contact, shock], [0.82, 0.50, 0.31]
        ):
            text.set_position((0.5 + t * s, y))
            text.set_visible(t >= 0.105)
        fig.canvas.draw()
        image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        if i == len(time) - 1:
            image.save(folder / "original-pod-final.png")
        images.append(image.convert("P", palette=Image.Palette.ADAPTIVE, colors=240))
    images[0].save(
        folder / "original-pod.gif",
        save_all=True,
        append_images=images[1:],
        duration=140,
        loop=0,
        disposal=2,
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--original", action="store_true", help="render the original POD-only benchmark"
    )
    if parser.parse_args().original:
        folder = ROOT / "results"
        measurements = json.loads((folder / "benchmark.json").read_text())
        with np.load(ROOT / "runs/fields.npz") as data:
            training_plot(data, measurements, folder)
            comparison(data, measurements, folder)
    else:
        from visualize_pareto import render_results

        render_results()
