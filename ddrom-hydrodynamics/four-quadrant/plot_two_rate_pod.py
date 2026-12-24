"""Plot the measured Pareto curves and the local-to-global POD/DG workflow."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

from two_rate_gate import plot, records, refinement_panel
from two_rate_pod import MODES, solve_two_rate
from two_rate_study import (
    DEFAULT_CACHE,
    RESULTS,
    initial,
    reference,
)


def pareto():
    _, broad, cases, refs = records()
    plot(
        [("Broad mesh sweep", broad), ("Fine-mesh sweep", refinement_panel(cases))],
        refs,
        RESULTS / "two-rate-pod-pareto.png",
        show_ae=False,
    )


def workflow(cache):
    case, n, steps = "shock_537001", 174, 192
    ref, _ = reference(case, cache)
    mask = []

    def save(t, q, flags, budget):
        if t == steps:
            mask.append(flags.copy())

    history = solve_two_rate(initial(case, n), steps, frames=2, observer=save)
    predicted = history[-1, ..., 0]
    fine = ref[..., 0]
    with np.load(RESULTS / "two-rate-pod-training.npz") as z:
        donor = z["tile"][..., 0]
    tiles = donor.reshape(4, 6, 4, 6).transpose(0, 2, 1, 3)
    i, j = np.unravel_index(np.ptp(tiles, axis=(2, 3)).argmax(), (4, 4))
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 7.4), layout="constrained")
    a, b, c, d, e, f = axes.flat
    fig.suptitle(
        "From local 6×6 POD elements to the two-rate global solve",
        fontsize=17,
        fontweight="bold",
    )
    a.imshow(donor, origin="lower", cmap="viridis", extent=(0, 24, 0, 24))
    a.add_patch(
        Rectangle((j * 6, i * 6), 6, 6, edgecolor="#ff784e", lw=2.3, fill=False)
    )
    a.set(
        title="Local DG donor • density", xlabel="24×24 window from a 512² trajectory"
    )
    modes = np.load(MODES).T.reshape(3, 6, 6)
    v = abs(modes).max()
    tiles_display = np.column_stack(
        [modes[0], np.full((6, 1), np.nan), modes[1], np.full((6, 1), np.nan), modes[2]]
    )
    b.imshow(
        tiles_display,
        cmap="RdBu_r",
        origin="lower",
        vmin=-v,
        vmax=v,
        interpolation="nearest",
    )
    b.set(
        title="Three fitted 6×6 POD modes",
        xlabel="Constant + three shapes per conserved field",
    )
    m = len(mask[0])
    c.imshow(
        mask[0],
        origin="lower",
        extent=(0, m, 0, m),
        cmap=ListedColormap(["#bae0d7", "#794560"]),
        vmin=0,
        vmax=1,
    )
    for tick in range(m + 1):
        c.axvline(tick, color="white", alpha=0.55, lw=0.3)
        c.axhline(tick, color="white", alpha=0.55, lw=0.3)
    mixed = np.argwhere(mask[0][:, 1:] != mask[0][:, :-1])
    y, x = mixed[np.linalg.norm(mixed - m / 2, axis=1).argmin()]
    x += 1
    smooth_x = x - 1 if not mask[0][y, x - 1] else x
    c.add_patch(Rectangle((smooth_x, y), 1, 1, edgecolor="#ff784e", lw=2, fill=False))
    c.plot([x, x], [y, y + 1], color="#ff8c2e", lw=3)
    c.annotate(
        "shared flux",
        (x, y + 0.5),
        (0.03, 0.88),
        textcoords="axes fraction",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        arrowprops={"arrowstyle": "->", "color": "#333333"},
    )
    c.set(
        title="29×29 assembled patches",
        xlabel="Green = smooth POD    Purple = shock DG",
    )
    for ax, field, title in (
        (d, fine, "512² DG reference"),
        (e, predicted, "174² two-rate POD/DG"),
    ):
        ax.imshow(
            field,
            origin="lower",
            extent=(0, 1, 0, 1),
            vmin=fine.min(),
            vmax=fine.max(),
            cmap="viridis",
        )
        ax.set_title(title)
        ax.set_xlabel("Density at t = 0.25")
    err = f.imshow(
        abs(predicted - fine), origin="lower", extent=(0, 1, 0, 1), cmap="magma", vmin=0
    )
    f.set(title="Absolute density error", xlabel="Both fields evaluated on 512² cells")
    fig.colorbar(err, ax=f, shrink=0.67)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.savefig(RESULTS / "two-rate-pod-workflow.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args()
    pareto()
    workflow(args.reference_dir)
