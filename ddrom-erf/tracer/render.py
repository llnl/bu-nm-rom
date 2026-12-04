"""Render an offline meeting figure and, when available, an H.264 animation."""

from pathlib import Path
import shutil
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.ticker import FormatStrFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
INK = "#112e44"
TEAL = "#006f70"


def present(full, rom, gold, dt, timing):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="white")
    label = fig.text
    label(
        0.053,
        0.951,
        "DD-ROM    /    ERF     •     SHEARED-WIND TRACER",
        color=TEAL,
        weight="bold",
        size=13,
    )
    label(
        0.053,
        0.891,
        "DD-LS-ROM predicts tracer transport in sheared wind",
        size=30,
        weight="bold",
    )
    label(
        0.053,
        0.836,
        "Training used 80- and 800-step runs on 6 × 6 patches. The 8 × 8 test array covers 1.78× the training area.",
        size=16,
    )
    clock = label(0.948, 0.951, "", ha="right", size=14, weight="bold", color=TEAL)
    images = []
    titles = []
    for i, x in enumerate([0.054, 0.366, 0.678]):
        ax = fig.add_axes([x, 0.315, 0.258, 0.246 * 16 / 9])
        title = ax.set_title("", fontsize=16, weight="bold", pad=11, color=INK)
        titles.append(title)
        image = ax.imshow(
            full[0].T,
            extent=[0, 8, 0, 8],
            origin="lower",
            interpolation="nearest",
            cmap="viridis" if i < 2 else "magma",
            vmin=0 if i == 2 else -0.02,
            vmax=0.016 if i == 2 else 0.51,
        )
        images.append(image)
        ax.set_xticks(range(0, 9, 2))
        ax.set_yticks(range(0, 9, 2))
        ax.set_xlabel("x (m)", fontsize=12, labelpad=3)
        if i == 0:
            ax.set_ylabel("Height (m)", fontsize=12)
        if i == 1:
            for k in range(1, 8):
                ax.axhline(k, color="white", alpha=0.32, lw=0.7)
                ax.axvline(k, color="white", alpha=0.32, lw=0.7)
        for spine in ax.spines.values():
            spine.set_visible(False)
        cax = fig.add_axes([x, 0.234, 0.258, 0.012])
        bar = fig.colorbar(
            image,
            cax=cax,
            orientation="horizontal",
            ticks=np.linspace(0, 0.016 if i == 2 else 0.5, 5 if i == 2 else 6),
        )
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=10, length=2)
        bar.ax.xaxis.set_major_formatter(
            FormatStrFormatter("%.4f" if i == 2 else "%.1f")
        )
    titles[1].set_text("DD-LS-ROM prediction")
    titles[2].set_text("Absolute tracer error")
    still_labels = [
        label(
            0.054,
            0.132,
            "4,096 values → 768 coordinates",
            size=17,
            weight="bold",
            color=TEAL,
        ),
        label(0.366, 0.132, "12 modes per patch", size=17, weight="bold", color=TEAL),
    ]
    score = label(0.678, 0.132, "", size=17, weight="bold", color=TEAL)
    still_labels.append(
        label(
            0.054,
            0.078,
            "ERF  ScalarAdvectionShearedU    •    Passive tracer in the x–z plane    •    Periodic x boundary    •    Shared POD basis",
            size=13,
        )
    )
    still_labels.append(
        label(
            0.054,
            0.035,
            "Kim & Choi, LLNL bu-nm-rom    /    Standalone scalar solver checked against the archived ERF solution at step 80.",
            size=11,
            color="#456477",
        )
    )

    def frame(step):
        last = step == len(full) - 1
        ref = gold if last else full[step]
        diff = np.abs(rom[step] - ref)
        titles[0].set_text("ERF reference" if last else "Full-grid scalar solver")
        for image, field in zip(images, (ref, rom[step], diff)):
            image.set_data(field.T)
        clock.set_text(f"Step {step:02d} / 80     •     {step * dt:.3f} s")
        score.set_text(
            f"{np.linalg.norm(diff) / np.linalg.norm(ref):.2%} relative L² error"
        )

    frame(80)
    fig.savefig(ROOT / "ERF-DD-FEM.png")
    if shutil.which("ffmpeg"):
        times = timing["median_ms"]
        for item in still_labels:
            item.set_visible(False)
        label(
            0.054,
            0.136,
            f"{timing['online_speedup_vs_full']:.2f}× online speedup",
            size=19,
            weight="bold",
            color=TEAL,
        )
        label(
            0.366,
            0.136,
            f"{timing['with_setup_speedup_vs_full']:.2f}× with setup",
            size=19,
            weight="bold",
            color=TEAL,
        )
        score.set_position((0.678, 0.136))
        score.set_fontsize(19)
        label(
            0.054,
            0.087,
            f"Full-grid Python solver   {times['full_online']:.3f} ms     →     DD-LS-ROM   {times['optimized_online']:.3f} ms"
            "        •        12 shared modes per patch        •        4,096 values → 768 coordinates",
            size=13,
            weight="bold",
        )
        label(
            0.054,
            0.043,
            "Median of 101 runs including reconstruction of all 81 fields. "
            "Online timing excludes setup and training. ERF supplies the final reference field.",
            size=12,
            color="#456477",
        )
        writer = FFMpegWriter(
            fps=10,
            codec="libx264",
            extra_args=["-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        )
        with writer.saving(fig, str(ROOT / "ERF-DD-FEM.mp4"), dpi=120):
            for step in [0] * 8 + list(range(81)) + [80] * 30:
                frame(step)
                writer.grab_frame()
    plt.close(fig)
