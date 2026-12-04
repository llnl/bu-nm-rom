"""Render exact simulation arrays and the measured patch rank at each time."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from vortex import ROOT, DT, DX


def render(full, rom, ranks, report, frames):
    stem = "ERF-DD-FEM-Vortex-Mixed"
    teal, ink, muted = "#006b68", "#132f46", "#466377"
    plt.rcParams.update(
        {
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": muted,
            "ytick.color": muted,
        }
    )
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="white")
    text = fig.text
    text(
        0.048,
        0.946,
        "DD-ROM    /    ERF     •     ISENTROPIC VORTEX",
        color=teal,
        size=13,
        weight="bold",
    )
    clock = text(0.95, 0.946, "", ha="right", size=14, color=teal, weight="bold")
    text(
        0.048,
        0.877,
        "Local POD bases follow sharp and smooth vortices",
        size=29,
        weight="bold",
    )
    text(
        0.048,
        0.825,
        "Four sharp and four smooth vortices share a 256 × 256 grid. Each 8 × 8 patch selects its basis every four time steps.",
        size=14.5,
    )
    arrays = [
        100 * (1 - full),
        100 * (1 - rom),
        np.where(ranks == 3, 0, np.where(ranks == 64, 1, 2)),
    ]
    limits = (
        np.floor(min(a.min() for a in arrays[:2])),
        np.ceil(max(a.max() for a in arrays[:2])),
    )
    images = []
    width = 0.251
    length = full.shape[-1] * DX
    for j, title in enumerate(
        [
            "Full-grid density deficit (%)",
            "Adaptive density deficit (%)",
            "POD modes per patch",
        ]
    ):
        x = 0.055 + j * 0.315
        ax = fig.add_axes([x, 0.316, width, width * 16 / 9])
        ax.set_title(title, size=15, weight="bold", pad=10, color=ink)
        lo, hi = limits if j < 2 else (0, 2)
        images.append(
            ax.imshow(
                arrays[j][0].T,
                origin="lower",
                extent=(0, length, 0, length),
                interpolation="nearest",
                cmap="viridis"
                if j < 2
                else ListedColormap(["#e6eff2", teal, "#e58f32"]),
                vmin=lo,
                vmax=hi,
            )
        )
        ticks = np.linspace(0, length, 5)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xlabel("x (m)", size=12, labelpad=1)
        if j == 0:
            ax.set_ylabel("y (m)", size=12)
        for spine in ax.spines.values():
            spine.set_visible(False)
        if j < 2:
            bar = fig.colorbar(
                images[j],
                cax=fig.add_axes([x, 0.236, width, 0.011]),
                orientation="horizontal",
                ticks=np.linspace(lo, hi, 6),
            )
            bar.outline.set_visible(False)
            bar.ax.tick_params(labelsize=10, length=2)
        else:
            for offset, color, label in [
                (0, "#e6eff2", "3"),
                (0.073, teal, "64"),
                (0.15, "#e58f32", "160"),
            ]:
                fig.add_artist(
                    Rectangle(
                        (x + offset, 0.224),
                        0.017,
                        0.025,
                        transform=fig.transFigure,
                        color=color,
                    )
                )
                text(x + offset + 0.024, 0.226, label, size=13)
    text(0.055, 0.141, "1,024 coupled patches", size=17, color=teal, weight="bold")
    error = text(0.37, 0.141, "", size=16, color=teal, weight="bold")
    rank = text(0.685, 0.141, "", size=16, color=teal, weight="bold")
    text(
        0.055,
        0.087,
        "Quiet patches retain three conserved means. Smooth patches use 64 modes. Sharp cores and their neighbors use 160 modes.",
        size=13,
    )
    text(
        0.055,
        0.041,
        "Standalone ERF vortex extension. Relative error is measured against the full-grid density deficit. The mixed-basis test uses three-stage Runge–Kutta.",
        size=11.5,
        color=muted,
    )

    def draw(i):
        for im, a in zip(images, arrays):
            im.set_data(a[i].T)
        clock.set_text(
            f"Step {i:02d} / {len(full) - 1}     •     {1000 * i * DT:.1f} ms"
        )
        error.set_text(f"{frames[i]['density']:.2%} relative L² error")
        rank.set_text(f"{ranks[i].mean():.1f} modes per patch on average")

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


if __name__ == "__main__":
    with np.load(ROOT / "mixed_frames.npz") as data:
        full, rom, ranks = [data[key] for key in ("full", "density", "ranks")]
    errors = [
        dict(density=np.linalg.norm(y - x) / np.linalg.norm(x - 1))
        for x, y in zip(full, rom)
    ]
    print("Final and peak errors", errors[-1], max(e["density"] for e in errors))
    render(full, rom, ranks, None, errors)
