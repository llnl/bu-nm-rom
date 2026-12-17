"""Plot verified load histories and a true-scale section through all six plies."""

import argparse
from pathlib import Path
import csv

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from PIL import Image
from finite import mesh, FACES, HERE, HALF_HEIGHT
from transfer16 import N, read, TARGET

INK, SUB, RULE, TEAL, AMBER = "#122e43", "#415e72", "#cfdae1", "#007c78", "#cf5319"
COLORS = np.array(["#38849c", "#e5a353", "#74bfa9", "#7f9cc7", "#d47b60", "#6ba8c2"])
ARCHIVE = HERE / "results/adaptive16"


def load_table(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def extract(root, reference, out):
    """Keep the material midplane, including the staggered fourth ply."""
    x, e, *_ = mesh(N)
    q = e[:, FACES].reshape(-1, 4)
    cut = q[(abs(x[q, 1]) < 1e-10).all(axis=1)]
    indices, faces = np.unique(cut.ravel(), return_inverse=True)
    faces = faces.reshape(-1, 4)
    X = x[indices][:, [0, 2]]
    ply = np.floor(X[faces, 1].mean(axis=1) / (2 * HALF_HEIGHT)).astype(int)
    np.testing.assert_array_equal(np.bincount(ply), [96 * N, 16 * N] * 3)
    levels = column(load_table(root / "loads.csv"), "strain")
    data = dict(X=X, faces=faces, ply=ply, levels=levels)
    for k, path in (("fem", reference / "fem16"), ("ddfem", root / "ddfem16")):
        index = {
            r["strain"]: i for i, r in enumerate(read(path / "history.json")["states"])
        }
        data[k] = np.stack(
            [
                np.load(path / f"u{index[s]:03d}.npy", mmap_mode="r")[indices][
                    :, [0, 2]
                ]
                for s in levels
            ]
        )
    np.savez_compressed(out / "sections.npz", **data)


def column(rows, key):
    return np.array([float(r[key] or 0.0) for r in rows])


def comparison(root, output):
    h = read(root / "summary.json")
    assert h["checks"]["ddfem"]["intersections"] == 0 and h["through"] == 0.50
    end = h["endpoint"]
    a, b = load_table(root / "loads.csv"), load_table(ARCHIVE / "previous.csv")
    x = 100 * column(a, "strain")
    np.testing.assert_array_equal(x, 100 * column(b, "strain"))

    point = np.abs(100 * column(a, "force_relative_error"))
    original = np.abs(100 * column(b, "force_relative_error"))
    k = np.argmax(original)
    base = b[-1].copy()
    base["curve_error"] = float(base["curve_error"])
    base["ddfem_s"] = float(base["ddfem_s"])
    fig = plt.figure(figsize=(14, 8), facecolor="white")
    fig.text(
        0.055,
        0.934,
        "16 × 16 WOODPILE     /     SIX ALTERNATING LAYERS",
        size=11,
        weight="bold",
        color=TEAL,
    )
    fig.text(
        0.055,
        0.865,
        "Load response through buckling and self-contact",
        size=23,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.055,
        0.806,
        f"Relative load-curve error changed from {base['curve_error']:.2%} to {end['curve_error']:.2%}.   The adaptive solve took {end['ddfem_s'] / 3600:.2f} hours versus {end['fem_s'] / 3600:.2f} hours for full FEM ({end['speedup']:.2f}× faster).",
        size=13,
        color=SUB,
    )
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.59, 1],
        height_ratios=[1, 0.89],
        left=0.077,
        right=0.957,
        top=0.709,
        bottom=0.167,
        wspace=0.25,
        hspace=0.62,
    )
    load = fig.add_subplot(grid[:, 0])
    err = fig.add_subplot(grid[0, 1])
    timing = fig.add_subplot(grid[1, 1])
    for ax, title in (
        (load, "Compressive load (kN)"),
        (err, "Absolute load error at each level (%)"),
        (timing, "Online solve time (hours)"),
    ):
        ax.set_title(title, fontsize=13, color=INK, weight="bold", pad=12, loc="left")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=SUB, length=0, pad=7, labelsize=10.5)
        if ax is timing:
            continue
        ax.grid(axis="y", color=RULE, lw=0.8)
        ax.set_xlim(-0.2, 51)
        ax.set_xticks(np.arange(0, 51, 10))
        ax.set_xlabel("Compression (%)", color=SUB, fontsize=11, labelpad=5)
    load.set_ylim(
        0,
        max(5, 1.1 * max(column(a, "fem_N").max(), column(a, "ddfem_N").max()) / 1000),
    )
    load.axvspan(32.5, 33.75, color="#e6eef1")
    load.plot(
        x,
        column(a, "fem_N") / 1000,
        color=INK,
        lw=2.5,
        marker="o",
        ms=5.8,
        label="Full FEM",
    )
    load.plot(
        x,
        column(b, "ddfem_N") / 1000,
        color=AMBER,
        ls="--",
        lw=1.9,
        marker="^",
        ms=4.4,
        label="Archived DD-FEM",
    )
    load.plot(
        x,
        column(a, "ddfem_N") / 1000,
        color=TEAL,
        lw=2.0,
        marker="o",
        ms=5,
        mfc="white",
        mew=1.5,
        label="Adaptive DD-FEM",
    )
    load.legend(loc="upper left", frameon=False, labelcolor=INK, fontsize=11)
    load.annotate(
        f"{x[k]:g}% compression\n{original[k]:.2f}% → {point[k]:.2f}% error",
        xy=(x[k], column(a, "ddfem_N")[k] / 1000),
        xytext=(23, 0.55),
        color=INK,
        fontsize=11,
        arrowprops=dict(arrowstyle="->", color=SUB, connectionstyle="arc3,rad=.32"),
    )
    err.plot(x[1:], original[1:], color=AMBER, ls="--", lw=1.7, marker="^", ms=3.4)
    err.plot(x[1:], point[1:], color=TEAL, lw=2, marker="o", ms=4)
    err.set_ylim(0, max(31, point.max() + 6))
    err.set_yticks([0, 10, 20, 30])
    err.text(
        x[k] - 2,
        original[k] - 0.4,
        f"{original[k]:.2f}%",
        ha="right",
        color=AMBER,
        size=10.5,
        weight="bold",
    )
    ix = np.argmax(point)
    err.text(
        x[ix] - 0.5,
        point[ix] + 3,
        f"{point[ix]:.2f}%",
        ha="center",
        color=TEAL,
        size=10.5,
        weight="bold",
    )
    timing.set_xlim(0, max(38, 1.25 * max(end["fem_s"], end["ddfem_s"]) / 3600))
    timing.set_ylim(-0.42, 2.51)
    timing.set_xticks([])
    timing.set_yticks([])
    for j, (name, t, c) in enumerate(
        [
            ("Full FEM", end["fem_s"], INK),
            ("Archived DD-FEM", base["ddfem_s"], AMBER),
            ("Adaptive DD-FEM", end["ddfem_s"], TEAL),
        ]
    ):
        timing.text(0, 2 - j + 0.19, name, color=INK, fontsize=10.5)
        timing.barh(2 - j - 0.15, t / 3600, height=0.29, color=c)
        timing.text(
            t / 3600 + 0.8,
            2 - j - 0.15,
            f"{t / 3600:.2f} h",
            va="center",
            color=c,
            weight="bold",
            fontsize=10.5,
        )
    fig.text(
        0.055,
        0.047,
        "The curve error uses the relative L² norm across 20 prescribed levels. Timings include online enrichment and exclude training, setup and the fine contact search.",
        color=SUB,
        fontsize=10,
    )
    fig.savefig(output / "comparison.png", dpi=155)
    plt.close(fig)


def draw(ax, data, i, k):
    points = data["X"] + data[k][i]
    ax.add_collection(
        PolyCollection(
            points[data["faces"]],
            facecolors=COLORS[data["ply"]],
            edgecolors=INK,
            linewidth=0.16,
        )
    )
    for z in (-0.03, 12 * HALF_HEIGHT * (1 - data["levels"][i])):
        ax.axhspan(z, z + 0.03, fc=INK)
    ax.set(xlim=(-0.01, 5.1), ylim=(-0.04, 1.19), aspect="equal")
    ax.axis("off")


def sections(data, rows, output):
    ix = [
        list(data["levels"]).index(s) for s in (0.225, 0.275, 0.325, 0.3375, 0.35, 0.5)
    ]
    fig, axes = plt.subplots(len(ix), 2, figsize=(15, 2.45 * len(ix) + 1.95))
    fig.subplots_adjust(
        left=0.037, right=0.97, bottom=0.098, top=0.835, hspace=0.38, wspace=0.075
    )
    fig.text(
        0.035,
        0.93,
        "All six layers during compression",
        color=INK,
        size=22,
        weight="bold",
    )
    fig.text(
        0.035,
        0.88,
        "y = 0 mm   •   Layers alternate X and Y   •   Layer 4 is offset by half a pitch along x",
        color=SUB,
        size=13,
    )
    for j, (k, name) in enumerate([("fem", "Full FEM"), ("ddfem", "Adaptive DD-FEM")]):
        for ax, i in zip(axes[:, j], ix):
            draw(ax, data, i, k)
            ax.text(
                0,
                1.04,
                f"{name}   ·   {100 * data['levels'][i]:g}%",
                weight="bold",
                color=INK if not j else TEAL,
                transform=ax.transAxes,
                fontsize=12,
            )
            ax.text(
                1,
                1.04,
                f"{float(rows[i][k + '_N']):,.2f} N",
                ha="right",
                color=INK,
                transform=ax.transAxes,
                fontsize=12,
            )
    fig.text(
        0.035,
        0.04,
        "Colors identify the original layers. Each cut runs from the center to the free edge at true displacement scale. Loads refer to the whole specimen.",
        color=SUB,
        size=11,
    )
    fig.savefig(output / "layers.png", dpi=165)
    plt.close(fig)


def movie(data, rows, summary, output):
    """Hold only matched equilibria. No interpolation through the snap."""
    frames = []
    durations = []
    x = 100 * data["levels"]
    end = summary["endpoint"]
    for i, s in enumerate(x):
        fig = plt.figure(figsize=(12, 6.4), dpi=90, facecolor="white")
        fig.text(
            0.043,
            0.928,
            "16 × 16 woodpile under compression",
            color=INK,
            fontsize=21,
            weight="bold",
        )
        fig.text(
            0.96,
            0.928,
            f"{s:g}% compression",
            ha="right",
            color=TEAL,
            fontsize=17,
            weight="bold",
        )
        ax = fig.add_axes([0.69, 0.225, 0.262, 0.536])
        ax.set_title(
            "Compressive load (kN)",
            loc="left",
            color=INK,
            weight="bold",
            fontsize=13,
            pad=14,
        )
        ax.set(
            xlim=(-1, 51),
            ylim=(
                -0.12,
                max(
                    5,
                    1.1
                    * max(column(rows, "fem_N").max(), column(rows, "ddfem_N").max())
                    / 1000,
                ),
            ),
        )
        ax.grid(axis="y", color=RULE)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=SUB, length=0, pad=6)
        ax.set_xlabel("Compression (%)", color=SUB, labelpad=6)
        for k, label, y, c in (
            ("fem", "Full FEM", 0.79, INK),
            ("ddfem", "Adaptive DD-FEM", 0.435, TEAL),
        ):
            fig.text(0.043, y, label, color=c, weight="bold", fontsize=14)
            fig.text(
                0.588,
                y,
                f"{float(rows[i][k + '_N']):,.1f} N",
                color=c,
                weight="bold",
                fontsize=14,
                ha="right",
            )
            draw(fig.add_axes([0.043, y - 0.294, 0.545, 0.27]), data, i, k)
            ax.plot(
                x[: i + 1],
                column(rows, k + "_N")[: i + 1] / 1000,
                color=c,
                lw=2,
                marker="o",
                ms=6 if k == "fem" else 4,
                markerfacecolor=c if k == "fem" else "white",
                mew=1.5,
            )
        fig.text(
            0.043,
            0.094,
            "Six layers at y = 0 mm    •    Center to free edge    •    True displacement scale",
            fontsize=11,
            color=SUB,
        )
        fig.text(
            0.043,
            0.035,
            f"Full curve     {end['curve_error']:.2%} relative load error     /     {end['speedup']:.2f}× online speed-up     /     {len(rows)} common compression levels",
            fontsize=12,
            weight="bold",
            color=TEAL,
        )
        fig.canvas.draw()
        frames.append(
            Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3]).quantize(
                colors=160, dither=Image.Dither.NONE
            )
        )
        durations.append(
            1700 if s in (33.75, 50) else 950 if s in (0, 27.5, 32.5) else 430
        )
        plt.close(fig)
    frames[0].save(
        output / "compression.gif",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        disposal=2,
        optimize=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ARCHIVE)
    p.add_argument("--reference", type=Path, default=TARGET)
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--extract",
        action="store_true",
        help="Create section data from full precision fields",
    )
    args = p.parse_args()
    root = args.root
    output = args.output or root
    output.mkdir(exist_ok=True, parents=True)
    if args.extract:
        extract(root, args.reference, output)
    with np.load((output if args.extract else root) / "sections.npz") as archive:
        data = dict(archive)
    rows = load_table(root / "loads.csv")
    np.testing.assert_array_equal(data["levels"], column(rows, "strain"))
    comparison(root, output)
    sections(data, rows, output)
    movie(data, rows, read(root / "summary.json"), output)
