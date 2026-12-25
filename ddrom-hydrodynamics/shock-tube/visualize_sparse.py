"""Show the implemented sparse output layer and the measured Sod rollout costs."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from benchmark import ROOT
from masked_decoder import MaskedAutoencoder
from visualize import BACKGROUND, BLUE, GRAY, GREEN, INK


def main():
    path = ROOT / "results"
    m = json.loads((path / "masked-comparison.json").read_text())
    decoder = MaskedAutoencoder.from_weights(path / "masked-weights.npz", 1)
    size = int(decoder.sizes.max())
    nch = m["channels"]
    mask = (
        (decoder.weights.output_matrix(size).toarray() != 0)
        .reshape(size, size - 1, nch)
        .any(axis=-1)
        .astype(int)
    )
    mask[[0, -1]] *= 2
    fig = plt.figure(figsize=(12.8, 6.8), facecolor=BACKGROUND)
    fig.text(
        0.055,
        0.921,
        "One hidden layer for sampled shock-tube fluxes",
        size=23,
        weight="bold",
    )
    fig.text(
        0.055,
        0.852,
        "Ten conserved averages per field enter each section. Each group uses a five-average stencil to reconstruct its fine cells.",
        size=12.5,
    )
    ax = fig.add_axes([0.088, 0.215, 0.39, 0.48])
    ax.imshow(
        mask,
        cmap=ListedColormap(["#f0f4f5", "#94b7c7", GREEN]),
        vmin=0,
        vmax=2,
        interpolation="nearest",
        aspect="auto",
    )
    ax.set(
        xticks=np.arange(0, size - 1, 2),
        xticklabels=np.arange(1, size, 2)[: len(np.arange(0, size - 1, 2))],
        yticks=[0, 3, 6, 9, size - 1],
        yticklabels=[1, 4, 7, 10, size],
        xlabel=f"Hidden block ({nch} SiLU units per block)",
        ylabel="Fine-cell output",
    )
    ax.set_title(
        f"Output mask for one {size}-cell group",
        loc="left",
        weight="bold",
        fontsize=15,
        pad=12,
    )
    ax.set_xticks(np.arange(-0.5, size - 1, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, size, 1), minor=True)
    ax.grid(which="minor", color="white", lw=1)
    ax.tick_params(which="minor", length=0)
    fig.text(
        0.062,
        0.072,
        "Green marks the two endpoint rows used in the time step.\nBlue connections are active during full reconstruction.",
        size=11.5,
        color=GRAY,
    )
    ax = fig.add_axes([0.646, 0.24, 0.29, 0.43])
    keys = ["all_hidden", "subnet", "existing_gate", "full_dg"]
    results = m["comparison"]
    bars = ax.barh(
        np.arange(4),
        [results[k]["median_seconds"] for k in keys],
        color=[BLUE, GREEN, GRAY, INK],
        height=0.5,
    )
    ax.set_yticks(
        np.arange(4),
        ["All hidden units", "Sampled subnet", "Original gate", "Full DG"],
        fontsize=11,
    )
    ax.invert_yaxis()
    ax.set_xlim(0, max(bar.get_width() for bar in bars) * 1.23)
    for y, bar in enumerate(bars):
        ax.text(
            bar.get_width() + 0.025,
            y,
            f"{bar.get_width():.3f} s",
            va="center",
            fontsize=11,
        )
    ax.set_xlabel("Median online time (s)")
    ax.grid(axis="x", alpha=0.17)
    fig.text(0.564, 0.728, "Global Sod solve", size=15, weight="bold")
    fig.text(
        0.564,
        0.088,
        "Reduced solves use 720 steps. Full DG uses 2,160.\nBoth masked solves use identical weights and fluxes.",
        size=11.5,
        color=GRAY,
    )
    fig.savefig(path / "masked-architecture.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
