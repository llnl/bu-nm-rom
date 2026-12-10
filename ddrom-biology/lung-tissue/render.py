"""Plot only solved fields, with common stress and displacement-error scales."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.tri import Triangulation
from PIL import Image

from alveoli import NODES, RIM, tri
from benchmark import cavity, position, wall_fields
from train_lung import training_runs

INK, DIM, TEAL, RED = "#112f43", "#456174", "#00776e", "#c24b2c"
STRESS = LinearSegmentedColormap.from_list(
    "stress",
    ["#122c54", "#19558b", "#1c96aa", "#80ccae", "#ffdb6b", "#f88136", "#be2c30"],
)
OUT = Path("runs")


def label(fig, x, y, s, size=12, c=INK, bold=False, ha="left"):
    return fig.text(
        x, y, s, fontsize=size, color=c, weight="bold" if bold else "normal", ha=ha
    )


def coords(kinds, u, mag=1):
    n = int(np.sqrt(len(kinds)))
    ij = np.indices((n, n))[::-1].reshape(2, -1).T
    return position(kinds) + ij[:, None, :] + mag * u


def draw_mesh(fig, box, xy, field, cmap, limit, patch=None):
    ax = fig.add_axes(box)
    n = int(np.sqrt(len(xy)))
    ax.set(aspect="equal", xlim=(-0.23, n * 1.10), ylim=(-0.23, n * 1.10))
    ax.axis("off")
    ids = (tri[None] + NODES * np.arange(n * n)[:, None, None]).reshape(-1, 3)
    mesh = Triangulation(*xy.reshape(-1, 2).T, ids)
    if patch is not None:
        ax.add_collection(
            PolyCollection(xy[patch][:, RIM], facecolor="#ffdfd4", edgecolor="none")
        )
    return ax.tripcolor(
        mesh, facecolors=field.ravel(), cmap=cmap, vmin=0, vmax=limit, rasterized=True
    )


def legend(fig, artist, x, y, w, ticks):
    cb = fig.colorbar(
        artist,
        cax=fig.add_axes([x, y, w, 0.012]),
        orientation="horizontal",
        ticks=ticks,
        extend="max" if artist.cmap is STRESS else "neither",
    )
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, labelsize=10, labelcolor=DIM, pad=4)


def renderer():
    with np.load(OUT / "states.npz") as z:
        U, u, kinds, mu, patch, loads = (
            z[key] for key in ("full", "reduced", "kinds", "mu", "patch", "loads")
        )
    report = json.loads((OUT / "results.json").read_text())
    row = report["cases"]["localized"]
    initial = position(kinds)
    A0 = cavity(initial)

    def expansion(fields, mask):
        return 100 * (
            cavity(initial + fields)[:, mask].sum(axis=1) / A0[mask].sum() - 1
        )

    curves = [(expansion(U, m), expansion(u, m)) for m in [patch, ~patch]]
    peak = np.linalg.norm(U, axis=-1).max()
    phase = np.linspace(0, 1, len(loads))
    training = list(training_runs(2))[-1]
    kt, mt, _, states = training
    local = coords(kt, states[-1])
    fig = Figure(figsize=(16, 9), dpi=100, facecolor="white")
    FigureCanvasAgg(fig)

    def text(*args, **kw):
        return label(fig, *args, **kw)

    def draw(i):
        fig.clear()
        text(0.034, 0.926, "Inflation of a lung tissue sheet", 26, INK, True)
        text(
            0.035,
            0.879,
            "256 air spaces    /    Pink cavities mark the 38 cells with 4× wall stiffness    /    Sheet deformation magnified 2×",
            14,
            DIM,
        )
        text(
            0.965,
            0.928,
            ("Inflation" if i < 10 else "Peak inflation" if i == 10 else "Deflation")
            + f"   ·   {i + 1} / {len(loads)}",
            15.5,
            TEAL,
            True,
            "right",
        )
        text(0.965, 0.883, f"Pressure   {loads[i]:.4f}", 13, DIM, False, "right")
        boxes = [(0.031, 0.179), (0.218, 0.25), (0.477, 0.25), (0.736, 0.232)]
        for j, (title, unit) in enumerate(
            [
                ("Local training", "3 × 3 full FEM snapshot"),
                ("Full FEM", "Wall stress"),
                ("Hyper-reduced DD-FEM", "Wall stress"),
                ("Displacement error", "% of peak FEM displacement"),
            ]
        ):
            x, w = boxes[j]
            text(x + w / 2, 0.806, title, 14.3, INK, True, "center")
            text(x + w / 2, 0.77, unit, 11.8, DIM, False, "center")
        draw_mesh(
            fig,
            [0.026, 0.424, 0.19, 0.322],
            local,
            np.repeat(mt[:, None], len(tri), axis=1),
            "Blues",
            4.4,
        )
        text(0.12, 0.412, "Darker walls are stiffer", 10.8, DIM, False, "center")
        text(0.12, 0.36, "30 clusters  ·  540 snapshots", 11, TEAL, True, "center")
        text(0.12, 0.322, "3 local cavity shapes", 11, INK, False, "center")
        for j, v in enumerate([U[i], u[i]]):
            x, w = boxes[j + 1]
            stress = np.linalg.norm(wall_fields(kinds, mu, v)[0], axis=-1)
            im = draw_mesh(
                fig,
                [x, 0.335, w, 0.4],
                coords(kinds, v, 2),
                stress,
                STRESS,
                0.25,
                patch,
            )
            legend(
                fig, im, x + 0.027, 0.311, w - 0.054, [0, 0.05, 0.1, 0.15, 0.2, 0.25]
            )
        error = np.linalg.norm((u[i] - U[i])[:, tri].mean(axis=2), axis=-1) * 100 / peak
        im = draw_mesh(
            fig, [0.736, 0.335, 0.232, 0.4], coords(kinds, U[i], 2), error, "magma", 0.5
        )
        legend(fig, im, 0.755, 0.311, 0.194, [0, 0.1, 0.2, 0.3, 0.4, 0.5])
        text(0.035, 0.214, "Air-space area gain (%)", 14, INK, True)
        text(0.248, 0.216, "Stiff region", 11.5, RED, True)
        text(0.342, 0.216, "Surrounding tissue", 11.5, TEAL, True)
        ax = fig.add_axes([0.058, 0.072, 0.422, 0.116])
        for (ref, pred), color in zip(curves, [RED, TEAL]):
            ax.plot(phase, ref, lw=2.5, c=color)
            ax.scatter(
                phase,
                pred,
                s=20,
                c=color,
                edgecolors="white",
                linewidths=0.6,
                zorder=3,
                clip_on=False,
            )
            ax.scatter(
                phase[i],
                pred[i],
                s=92,
                c=color,
                edgecolors="white",
                linewidths=1,
                zorder=5,
                clip_on=False,
            )
        ax.axvline(phase[i], color=INK, lw=1, alpha=0.6)
        ax.set(
            xlim=(0, 1), ylim=(-0.1, 10), xticks=np.linspace(0, 1, 5), yticks=[0, 5, 10]
        )
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=DIM, labelsize=10)
        text(
            0.269,
            0.012,
            "Fraction of cycle     /     FEM lines     ·     DD-FEM dots",
            10.5,
            DIM,
            False,
            "center",
        )
        text(0.526, 0.214, "Median online time", 14, INK, True)
        text(
            0.965,
            0.216,
            "21 equilibria   /   3 runs per method",
            11.5,
            DIM,
            False,
            "right",
        )
        text(
            0.526,
            0.144,
            f"{row['full']['median']:.3f} s   →   {row['reduced']['median']:.3f} s",
            20,
            INK,
            True,
        )
        text(0.965, 0.144, f"{row['speedup']:.2f}× faster", 19, TEAL, True, "right")
        e = row["errors"]
        text(
            0.526,
            0.086,
            f"Relative errors    {e['displacement']:.3%} displacement   /   {e['wall_stress']:.2%} wall stress",
            12.4,
            DIM,
        )
        text(
            0.526,
            0.039,
            f"Linear system    {row['full']['linear_system_size']:,}  →  {row['reduced']['linear_system_size']:,} unknowns",
            12.4,
            DIM,
        )
        fig.canvas.draw()
        return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())

    return draw, len(loads)


def main():
    folder = OUT / "frames"
    folder.mkdir(exist_ok=True)
    draw, count = renderer()
    images = []
    for i in range(count):
        im = draw(i)
        im.save(folder / f"{i:03d}.png")
        if i == count // 2:
            im.save(OUT / "preview.png")
        images.append(
            im.resize((1120, 630), Image.Resampling.LANCZOS).quantize(
                240, dither=Image.Dither.NONE
            )
        )
    images[0].save(
        OUT / "inflation.gif",
        save_all=True,
        append_images=images[1:],
        duration=320,
        loop=0,
    )
    if shutil.which("ffmpeg"):
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                "25/8",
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
                str(OUT / "inflation.mp4"),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
