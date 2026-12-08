"""Render the transfer test with fixed, shared density scales."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from vortex import ROOT

INK = "#132f46"
TEAL = "#006e70"


def render(full, rom, result, errors):
    hyper = "nonlinear_fraction" in result
    reduced = "mean_decoded_patches" in result
    stem = "ERF-DD-FEM-Vortex" + ("-Reduced" if reduced else "-Hyper" if hyper else "")
    # Positive values represent lower density than the undisturbed air.
    full, rom = -100 * full, -100 * rom
    difference = np.abs(full - rom)
    side = result["test_grid"] * result["dx"]
    limits = (np.floor(min(full.min(), rom.min())), np.ceil(max(full.max(), rom.max())))
    error_limit = np.ceil(difference.max() * 10) / 10
    plt.rcParams.update(
        {
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="white")
    text = fig.text
    text(
        0.05,
        0.948,
        "DD-ROM    /    ERF     •     ISENTROPIC VORTEX",
        color=TEAL,
        size=13,
        weight="bold",
    )
    clock = text(0.95, 0.948, "", ha="right", color=TEAL, size=14, weight="bold")
    text(
        0.05,
        0.881,
        "Hyper-reduced DD-LS-ROM for eight advecting vortices"
        if hyper
        else "DD-LS-ROM transfers from one vortex to eight in compressible flow",
        size=26,
        weight="bold",
    )
    text(
        0.05,
        0.826,
        f"Each 8 × 8 patch reuses 80 modes. QDEIM samples 48 sites per active patch, averaging {result['nonlinear_fraction']:.1%} of all nonlinear flux sites."
        if hyper
        else "Training used 48 × 48 grids with one vortex each. The 256 × 256 test grid reuses 80 modes on each of 1,024 patches.",
        size=15,
    )
    images = []
    for i, title in enumerate(
        [
            "Full-grid density deficit (%)",
            "DD-LS-ROM density deficit (%)",
            "Absolute error (percentage points)",
        ]
    ):
        left = 0.055 + i * 0.315
        ax = fig.add_axes([left, 0.323, 0.254, 0.254 * 16 / 9])
        ax.set_title(title, size=14, weight="bold", pad=10, color=INK)
        lo, hi = limits if i < 2 else (0, error_limit)
        im = ax.imshow(
            full[0].T,
            origin="lower",
            extent=(0, side, 0, side),
            cmap="viridis" if i < 2 else "magma",
            vmin=lo,
            vmax=hi,
            interpolation="nearest",
        )
        images.append(im)
        ticks = np.linspace(0, side, 5)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xlabel("x (m)", size=12, labelpad=2)
        if i == 0:
            ax.set_ylabel("y (m)", size=12)
        if i == 1:
            lines = (
                np.arange(1, result["test_grid"] // result["patch_side"])
                * result["patch_side"]
                * result["dx"]
            )
            ax.vlines(lines, 0, side, color="white", alpha=0.16, lw=0.5)
            ax.hlines(lines, 0, side, color="white", alpha=0.16, lw=0.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        cax = fig.add_axes([left, 0.242, 0.254, 0.012])
        cb = fig.colorbar(
            im, cax=cax, orientation="horizontal", ticks=np.linspace(lo, hi, 6)
        )
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=10, length=2)
    text(
        0.055,
        0.144,
        f"{result['area_ratio']:.1f}× the training area",
        size=17,
        weight="bold",
        color=TEAL,
    )
    text(
        0.37,
        0.144,
        f"{result['full_dof']:,} → {result['reduced_dof']:,} DOFs",
        size=17,
        weight="bold",
        color=TEAL,
    )
    score = text(0.685, 0.144, "", size=16, weight="bold", color=TEAL)
    times = result["median_seconds"]
    if reduced:
        text(
            0.055,
            0.089,
            f"Five-run medians    •    Full grid {times['native_full']:.3f} s    •    Previous DD-LS-ROM {times['hyper']:.3f} s    •    Reduced stages {times['reduced']:.3f} s    •    {result['speedup_vs_native_full']:.2f}× vs. full grid",
            size=13,
        )
        text(
            0.055,
            0.043,
            "Standalone ERF vortex extension with parallel C++ kernels. All runs save 97 states. Timing excludes training and operator assembly.",
            size=11.5,
            color="#456477",
        )
    elif hyper:
        text(
            0.055,
            0.089,
            f"Median of five runs    •    Python full grid {times['full']:.3f} s    •    Python DD-LS-ROM {times['rom']:.3f} s    •    C++ full grid {times['native_full']:.3f} s    •    C++ DD-LS-ROM + QDEIM {times['hyper']:.3f} s",
            size=12.5,
        )
        text(
            0.055,
            0.043,
            "Standalone ERF vortex extension. C++ kernels use parallel dispatch. All runs include 97 outputs and exclude training and setup.",
            size=11.5,
            color="#456477",
        )
    else:
        text(
            0.055,
            0.088,
            f"Median runtime over five runs     •     Full grid {times['full']:.2f} s     •     DD-LS-ROM {times['rom']:.2f} s     •     Both solvers evaluate fluxes on the full grid.",
            size=13,
        )
        text(
            0.055,
            0.042,
            "Standalone Python extension of ERF’s advecting isentropic vortex. Density deficit is relative to free-stream density. Timing excludes training and setup.",
            size=11.5,
            color="#456477",
        )

    def draw(i):
        for im, q in zip(images, (full[i], rom[i], difference[i])):
            im.set_data(q.T)
        clock.set_text(
            f"Step {i:02d} / {result['steps']}     •     {1000 * i * result['dt']:.1f} ms"
        )
        score.set_text(f"{errors[i]['density']:.2%} relative L² error in deficit")

    draw(len(full) - 1)
    fig.savefig(ROOT / (stem + ".png"))
    writer = FFMpegWriter(
        fps=10,
        codec="libx264",
        extra_args=["-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    with writer.saving(fig, str(ROOT / (stem + ".mp4")), dpi=120):
        for i in [0] * 12 + list(range(len(full))) + [len(full) - 1] * 28:
            draw(i)
            writer.grab_frame()
    plt.close(fig)
