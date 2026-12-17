"""Render the larger-domain experiment and its measured online performance."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from render import INK, TEAL


def present(full, rom, metrics, errors, out, *, serial_times=None):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    times = metrics["median_online_ms"]
    if serial_times is None:
        serial_times = times
    serial_ratio = serial_times["full"] / serial_times["previous"]
    stride = metrics.get("frame_stride", 1)
    extended = stride > 1
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="white")
    text = fig.text
    text(
        0.052,
        0.949,
        "DD-ROM    /    ERF     •     SHEARED-WIND TRACER",
        size=13,
        color=TEAL,
        weight="bold",
    )
    if extended:
        title = f"Eight plumes on {metrics['area_ratio']:.1f}× the training area with 12 shared modes"
        subtitle = "POD training combined 80- and 800-step single-plume runs on 6 × 6 patches. The test uses 32 × 32 patches."
    else:
        title = f"One shared basis predicts eight plumes on {metrics['area_ratio_to_training']:.1f}× the training area"
        subtitle = "Training used 80- and 800-step single-plume runs on 6 × 6 patches. All 32 × 32 test patches share the same 12 modes."
    text(0.052, 0.886, title, size=26, weight="bold")
    text(0.052, 0.832, subtitle, size=15)
    clock = text(0.95, 0.949, "", ha="right", color=TEAL, size=14, weight="bold")
    side = metrics["domain_side_m"]
    patches = metrics["grid"] // metrics["patch_cells"]
    images = []
    for i, title in enumerate(
        ("Full-grid Python solver", "DD-LS-ROM prediction", "Absolute tracer error")
    ):
        x = 0.055 + i * 0.315
        ax = fig.add_axes([x, 0.32, 0.253, 0.253 * 16 / 9])
        ax.set_title(title, size=16, pad=10, weight="bold", color=INK)
        if i < 2:
            lo, hi = (-0.15, 0.60) if extended else (-0.02, 0.5)
        else:
            lo, hi = 0, max(0.01, np.ceil(metrics["max_absolute_error"] * 100) / 100)
        image = ax.imshow(
            full[0].T,
            origin="lower",
            interpolation="nearest",
            vmin=lo,
            vmax=hi,
            extent=[0, side, 0, side],
            cmap="viridis" if i < 2 else "magma",
        )
        images.append(image)
        ticks = np.linspace(0, side, 5)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xlabel("x (m)", size=12, labelpad=2)
        if i == 0:
            ax.set_ylabel("Height (m)", size=12)
        if i == 1:
            for k in np.linspace(0, side, patches + 1)[1:-1]:
                ax.axhline(k, lw=0.45, color="white", alpha=0.18)
                ax.axvline(k, lw=0.45, color="white", alpha=0.18)
        for spine in ax.spines.values():
            spine.set_visible(False)
        cax = fig.add_axes([x, 0.242, 0.253, 0.012])
        bar = fig.colorbar(
            image,
            cax=cax,
            orientation="horizontal",
            ticks=np.linspace(lo if extended else 0, hi, 6),
        )
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=10, length=2)
    text(
        0.055,
        0.145,
        f"{serial_ratio:.2f}× with serial decoding",
        size=18,
        weight="bold",
        color=TEAL,
    )
    text(
        0.37,
        0.145,
        f"{metrics['full_dof']:,} → {metrics['reduced_dof']:,} DOFs",
        size=18,
        weight="bold",
        color=TEAL,
    )
    score = text(0.685, 0.145, "", size=18, weight="bold", color=TEAL)
    text(
        0.055,
        0.088,
        f"Serial medians: full grid {serial_times['full']:.2f} ms, DD-LS-ROM {serial_times['previous']:.2f} ms. "
        f"All {metrics['steps'] + 1} fields reconstructed. Training and setup excluded.",
        size=13,
    )
    text(
        0.055,
        0.04,
        f"{metrics['backend']} decoder: {metrics['speedup']:.2f}× vs full grid "
        f"({times['full']:.2f} ms / {times['rom']:.2f} ms). Medians of {metrics['trials']} trials.",
        size=12,
        color="#456477",
    )

    def draw(index):
        step = index * stride
        for image, field in zip(
            images, (full[index], rom[index], abs(rom[index] - full[index]))
        ):
            image.set_data(field.T)
        clock.set_text(
            f"Step {step:02d} / {metrics['steps']}     •     {step * metrics['dt']:.3f} s"
        )
        score.set_text(f"{errors[step]:.2%} relative L² error")

    draw(len(full) - 1)
    fig.savefig(out.with_suffix(".png"))
    writer = FFMpegWriter(
        fps=12 if extended else 10,
        codec="libx264",
        extra_args=["-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    with writer.saving(fig, str(out.with_suffix(".mp4")), dpi=120):
        for step in [0] * 12 + list(range(len(full))) + [len(full) - 1] * 32:
            draw(step)
            writer.grab_frame()
    plt.close(fig)
