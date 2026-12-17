"""Plot a completed 8 x 8 sweep and optional audited compression trajectories."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

from select_workers import COUNTS, summarize

INK, MUTE, LINE = "#132c43", "#4d657b", "#dce6ee"
FEM, DD = "#284896", "#00806e"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": MUTE,
        "xtick.color": MUTE,
        "ytick.color": MUTE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": LINE,
        "axes.axisbelow": True,
        "font.size": 11,
    }
)


def panels(header, detail):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.25))
    fig.subplots_adjust(left=0.078, bottom=0.21, right=0.965, top=0.736, wspace=0.23)
    fig.text(0.044, 0.905, header, weight="bold", size=21)
    fig.text(0.045, 0.843, detail, size=11.5, color=MUTE)
    for ax in axes:
        ax.tick_params(length=0, pad=8)
        ax.grid(axis="y", color=LINE, lw=0.8)
        ax.yaxis.set_major_locator(MaxNLocator(6))
    return fig, axes


def series(ax, x, y, full):
    ax.plot(
        x,
        y,
        marker="o" if full else "s",
        lw=2.3,
        ms=5.6,
        color=FEM if full else DD,
        label="Full FEM" if full else "DD-FEM",
        linestyle="-" if full else "--",
        markerfacecolor=FEM if full else "white",
        markeredgewidth=1.5,
    )


def save(fig, path, foot):
    fig.text(0.045, 0.05, foot, color=MUTE, size=10.7)
    fig.savefig(path, dpi=158, facecolor="white")
    plt.close(fig)


def scaling(folder, output):
    data = json.loads((folder / "scaling.json").read_text())
    rows, n = summarize(data)
    fig, (a, b) = panels(
        "How core count affects the 8 × 8 woodpile solve",
        "Dane   /   One node   •   73,728 bricks in the symmetry quarter   •   0%, 2.5% and 5% compression",
    )
    ticks = np.arange(len(COUNTS))
    for ax, title in [(a, "Online solve time (s)"), (b, "Speed-up over one core")]:
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=14)
        ax.set_xticks(ticks, COUNTS)
        ax.set_xlabel("CPU cores", labelpad=7)
        ax.axvspan(
            COUNTS.index(n) - 0.22, COUNTS.index(n) + 0.22, color="#e2f3ef", zorder=-1
        )
        ax.set_xlim(-0.35, len(COUNTS) - 0.65)
    for key in ["fem", "dd"]:
        series(a, ticks, [r[key + "_s"] for r in rows], key == "fem")
        series(b, ticks, [r[key + "_scaling"] for r in rows], key == "fem")
    a.set_ylim(bottom=0)
    b.set_ylim(bottom=0)
    b.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}×"))
    a.legend(loc="upper right", frameon=False)
    save(
        fig,
        output / "scaling.png",
        f"The shaded band marks {n} cores, the fastest combined run. Each point represents one solve before filament self-contact.",
    )

    return n


def compression(folder, output, workers):
    stats = json.loads((folder / "validation.json").read_text())
    with (folder / "independent.csv").open() as f:
        rows = list(csv.DictReader(f))
    x = np.array([100 * float(r["strain"]) for r in rows])

    def y(name):
        return np.array([float(r[name]) for r in rows])

    f, d = y("full_N"), y("dd_N")
    if len(rows) != 20 or x[-1] != 50 or not np.all(np.diff(x) > 0):
        raise ValueError("Expected the complete 20-level path")
    error = np.linalg.norm(f - d) / np.linalg.norm(f)
    np.testing.assert_allclose(error, stats["relative_load_curve_error"], atol=1e-12)
    np.testing.assert_allclose(
        y("full_cumulative_seconds")[-1] / y("dd_cumulative_seconds")[-1],
        stats["speedup"],
    )
    fig, (a, b) = panels(
        "Compression through self-contact in the 8 × 8 woodpile",
        f"Dane   /   {workers} cores   •   {stats['speedup']:.2f}× online speed-up   •   {error:.2%} relative load-curve error   •   {stats['final_displacement_error']:.2%} final displacement error",
    )
    for ax, label in [(a, "Platen force (N)"), (b, "Cumulative online time (min)")]:
        ax.set_title(label, loc="left", fontsize=13, weight="bold", pad=14)
        ax.set_xlabel("Compression (%)", labelpad=7)
        ax.set_xlim(-1.2, 51.2)
        ax.set_xticks(range(0, 51, 10))
        ax.axvline(stats["full_onset"][1] * 100, lw=1.1, color=MUTE, ls=":")
        ax.text(
            stats["full_onset"][1] * 100 - 1,
            0.945,
            "First contact",
            transform=ax.get_xaxis_transform(),
            fontsize=9.5,
            color=MUTE,
            ha="right",
        )
    for key, col in [("full", f), ("dd", d)]:
        series(a, x, col, key == "full")
        series(b, x, y(key + "_cumulative_seconds") / 60, key == "full")
    for ax in (a, b):
        ax.set_ylim(bottom=0)
    a.legend(loc="upper left", frameon=False, bbox_to_anchor=(0, 0.84))

    def span(key):
        lower, upper = stats[key + "_onset"]
        return f"{100 * lower:.3f}–{100 * upper:.3f}%"

    save(
        fig,
        output / "compression.png",
        f"Layers 3 and 5 first register contact at {span('full')} compression in full FEM and {span('dd')} in DD-FEM. Dotted line marks FEM onset.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, help="Save images in another directory")
    args = parser.parse_args()
    output = args.output or args.folder
    output.mkdir(parents=True, exist_ok=True)
    count = scaling(args.folder, output)
    if (args.folder / "validation.json").is_file():
        compression(args.folder, output, count)
