"""Show the last cycle with fixed color scales and matching FEM traces."""

import json
import shutil
import subprocess
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from PIL import Image


def make_renderer(out):
    """Load saved fields on request without running the simulation on import."""
    with np.load(out / "fields.npz") as z:
        Q, P, q, p = (z[k][-41:] for k in ("Q", "P", "q", "p"))
        area, xy, t = z["area"], z["curves"], z["times"][-41:] - 2
    report = json.loads((out / "results.json").read_text())
    m = report["models"]
    ink, dim, teal, orange = "#102e41", "#465f73", "#007f78", "#cf4827"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": ink,
            "axes.edgecolor": "#afbec7",
            "xtick.color": dim,
            "ytick.color": dim,
            "font.size": 11,
        }
    )
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor="white")
    lines = np.stack([xy[:, :-1:4], xy[:, 4::4]], axis=2).reshape(-1, 2, 2)
    widths = (1.45 + 11 * np.sqrt(area)).repeat(64)
    colors = [
        ["#392766", "#7251a3", "#c54679", "#ee7041", "#fcba47"],
        ["#292663", "#2854a3", "#0089a1", "#29b795", "#b5d747"],
    ]

    def label(x, y, s, size=12, c=ink, bold=False, ha="left"):
        fig.text(
            x, y, s, fontsize=size, color=c, weight="bold" if bold else "normal", ha=ha
        )

    def draw(i):
        fig.clear()
        label(
            0.035, 0.925, "A pulse through a branching vascular network", 25, ink, True
        )
        label(
            0.036,
            0.879,
            f"Hyper-reduced DD-FEM    /    {len(area)} vessels    /    {report['interior_modes']} interior POD modes    /    {report['samples']} of {q.shape[-1]} drag samples",
            14,
            dim,
        )
        label(0.963, 0.927, f"Cycle 3    ·    {t[i]:.3f}", 17, teal, True, "right")
        label(0.963, 0.881, "Dimensionless model", 12, dim, False, "right")
        velocity = (q[i, :, 1:] + q[i, :, :-1]) / (2 * area[:, None])
        for j, (title, field, limit) in enumerate(
            [("Pressure", p[i], 1.2), ("Mean axial velocity", velocity, 0.6)]
        ):
            x = 0.035 + j * 0.305
            label(x + 0.14, 0.809, title, 16, ink, True, "center")
            ax = fig.add_axes([x, 0.315, 0.28, 0.475])
            cmap = LinearSegmentedColormap.from_list("wave", colors[j])
            coll = LineCollection(
                lines,
                linewidths=widths,
                cmap=cmap,
                norm=Normalize(0, limit),
                capstyle="round",
            )
            coll.set_array(field.reshape(-1, 4).mean(axis=1))
            ax.add_collection(coll)
            ax.set(xlim=(-0.03, 1.02), ylim=(-0.492, 0.492), aspect="equal")
            ax.axis("off")
            cb = fig.colorbar(
                coll,
                cax=fig.add_axes([x + 0.018, 0.285, 0.244, 0.013]),
                orientation="horizontal",
                ticks=np.linspace(0, limit, 5),
            )
            cb.outline.set_visible(False)
            cb.ax.tick_params(length=2, pad=5)
        label(0.666, 0.81, "Full FEM", 12, ink, True)
        label(0.752, 0.81, "●  Hyper-reduced DD-FEM", 12, orange, True)
        for j, (title, f, g) in enumerate(
            [
                ("Pressure near the uppermost outlet", P[:, 31, -1], p[:, 31, -1]),
                ("Inlet flow rate", Q[:, 0, 0], q[:, 0, 0]),
            ]
        ):
            y = 0.568 - j * 0.286
            label(0.666, y + 0.177, title, 13, ink, True)
            ax = fig.add_axes([0.696, y, 0.265, 0.151])
            ax.plot(t, f, color=ink, lw=2.6)
            ax.scatter(
                t[::2],
                g[::2],
                s=26,
                c=orange,
                edgecolors="white",
                linewidths=0.6,
                zorder=3,
                clip_on=False,
            )
            ax.axvline(t[i], color=teal, lw=1.8, alpha=0.8)
            ax.scatter(
                t[i],
                g[i],
                s=94,
                c=teal,
                edgecolors="white",
                linewidths=1.2,
                zorder=4,
                clip_on=False,
            )
            ax.set(xlim=(0, 1), ylim=(0, max(f) * 1.14), xticks=np.linspace(0, 1, 5))
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.25)
            ax.tick_params(labelsize=10)
        label(0.828, 0.209, "Fraction of cycle", 11, dim, False, "center")
        bg = fig.add_axes([0.035, 0.035, 0.93, 0.14], facecolor="#eef4f6")
        bg.set(xticks=[], yticks=[])
        bg.spines[:].set_visible(False)
        e = m["HR"]["errors"]
        for x, name, value in [
            (0.055, "Online speedup", f"{m['HR']['speedup']:.2f}×"),
            (
                0.23,
                f"Median time for {report['steps']} steps",
                f"{1000 * m['FEM']['median']:.1f} → {1000 * m['HR']['median']:.1f} ms",
            ),
            (0.50, "Pressure error", f"{e['pressure']:.4%}"),
            (0.67, "Velocity error", f"{e['velocity']:.4%}"),
            (0.838, "Flow error", f"{e['flow']:.4%}"),
        ]:
            label(x, 0.124, name, 12, dim)
            label(x, 0.065, value, 18, teal, True)
        fig.canvas.draw()
        return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())

    return draw, len(t), fig


def main():
    out = Path("runs")
    folder = out / "frames"
    folder.mkdir(exist_ok=True)
    draw, count, fig = make_renderer(out)
    images = []
    for i in range(count):
        im = draw(i)
        im.save(folder / f"{i:03d}.png")
        if i == count // 2:
            im.save(out / "preview.png")
        images.append(
            im.resize((1120, 630), Image.Resampling.LANCZOS).quantize(
                240, dither=Image.Dither.NONE
            )
        )
    images[0].save(
        out / "wave.gif", save_all=True, append_images=images[1:], duration=180, loop=0
    )
    if shutil.which("ffmpeg"):
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                "50/9",
                "-i",
                str(folder / "%03d.png"),
                "-frames:v",
                str(count),
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-movflags",
                "+faststart",
                str(out / "wave.mp4"),
            ],
            check=True,
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
