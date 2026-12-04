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
    local = "local_history" in report["median_seconds"]
    stem = "ERF-DD-FEM-Vortex-Local" if local else "ERF-DD-FEM-Vortex-Adaptive"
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
        "Adaptive DD-LS-ROM follows eight moving vortices",
        size=29,
        weight="bold",
    )
    text(
        0.048,
        0.825,
        "A shared basis trained on 80 × 80 grids serves 1,024 patches on the 256 × 256 test grid. Each patch updates its rank every step.",
        size=14.5,
    )
    arrays = [100 * (1 - full), 100 * (1 - rom), ranks]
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
        lo, hi = limits if j < 2 else (3, 64)
        images.append(
            ax.imshow(
                arrays[j][0].T,
                origin="lower",
                extent=(0, length, 0, length),
                interpolation="nearest",
                cmap="viridis" if j < 2 else ListedColormap(["#e6eff2", teal]),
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
                (0, "#e6eff2", "3 means"),
                (0.112, teal, "64 modes"),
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
    speedup = report["speedup"]["local_history" if local else "full"]
    text(
        0.055,
        0.141,
        f"{speedup:.2f}× faster than full grid",
        size=17,
        color=teal,
        weight="bold",
    )
    error = text(0.37, 0.141, "", size=16, color=teal, weight="bold")
    rank = text(0.685, 0.141, "", size=16, color=teal, weight="bold")
    t = report["median_seconds"]
    if local:
        text(
            0.055,
            0.087,
            f"Final-output benchmark    •    Full grid {t['full']:.3f} s    •    DD-LS-ROM with three stages {t['local_rk3']:.3f} s    •    Two stages after startup {t['local_history']:.3f} s",
            size=13,
        )
        text(
            0.055,
            0.041,
            "Standalone ERF extension. Times are medians of three runs excluding training and assembly. The animation uses a separate run with all 97 states.",
            size=11.5,
            color=muted,
        )
    else:
        text(
            0.055,
            0.087,
            f"Median of five runs    •    Full grid {t['full']:.3f} s    •    Fixed 80 modes {t['previous80']:.3f} s    •    Fixed 64 modes {t['smooth64']:.3f} s    •    Adaptive {t['adaptive']:.3f} s",
            size=13,
        )
        text(
            0.055,
            0.041,
            "Standalone ERF vortex extension. All runs store 97 states and exclude offline training and assembly. Error is relative to the full-grid density deficit.",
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
