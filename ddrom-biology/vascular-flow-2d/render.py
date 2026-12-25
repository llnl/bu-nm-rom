"""Animate two pulse periods from the saved fields of both solvers."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.tri import Triangulation
from PIL import Image

from vessels import Element, mesh, network, rotation


def visual_data(out):
    report = json.loads((out / "results.json").read_text())
    with np.load(out / "states.npz") as z:
        U, P, u, p, t = [z[key][-41:] for key in ("U", "P", "u", "p", "times")]
    coords, triangles = [], []
    fields = [[] for _ in range(4)]
    voff = poff = point = 0
    for j, (kind, origin, turn) in enumerate(network()):
        g = mesh(kind, report["n"])
        e = Element(g, report["dt"], report["nu"])
        coords.append(g.xy @ rotation(turn).T + origin)
        triangles.append(g.tri + point)
        point += len(g.xy)
        a, b = (
            x[:, voff : voff + len(e.mass)].reshape(len(t), -1, 2)[:, g.edges]
            for x in (U, u)
        )
        for bucket, v in zip(fields[:3], (a, b, b - a)):
            bucket.append(np.linalg.norm(v.mean(axis=2), axis=-1))
        grad = e.grad.transpose(0, 2, 1) @ b
        fields[3].append(grad[:, :, 0, 1] - grad[:, :, 1, 0])
        if j == 1:
            center = np.abs(g.xy[g.tri].mean(axis=1)).max(axis=1) < 0.19
            pressure = [
                x[:, poff : poff + len(e.area)][:, center].mean(axis=1) for x in (P, p)
            ]
        voff += len(e.mass)
        poff += len(e.area)
    xy = np.vstack(coords)
    triangulation = Triangulation(xy[:, 0], xy[:, 1], np.vstack(triangles))
    return report, t, triangulation, [np.hstack(x) for x in fields], pressure


def renderer(out):
    report, t, tri, fields, pressure = visual_data(out)
    ink, dim, teal, orange = "#112f43", "#486174", "#00776e", "#ca4822"
    fig = Figure(figsize=(16, 9), dpi=100, facecolor="white")
    FigureCanvasAgg(fig)

    def label(x, y, s, size=12, c=ink, bold=False, ha="left"):
        return fig.text(
            x, y, s, fontsize=size, color=c, weight="bold" if bold else "normal", ha=ha
        )

    label(0.035, 0.928, "Pulsatile flow through three bifurcations", 26, ink, True)
    label(
        0.036,
        0.88,
        "2D incompressible Navier–Stokes    /    10 vessel components    /    1 inlet and 4 outlets    /    dimensionless units",
        14,
        dim,
    )
    clock = label(0.963, 0.928, "", 16, teal, True, "right")
    speed = LinearSegmentedColormap.from_list(
        "speed", ["#1e2a60", "#25599b", "#009eac", "#76d4aa", "#f9d04d", "#de5527"]
    )
    vort = LinearSegmentedColormap.from_list(
        "curl", ["#08366f", "#307ec0", "#dce4ea", "#e7845e", "#9f132f"]
    )
    limit = 0.003 * np.ceil(fields[2].max() / 0.003)
    artists = []
    for j, (name, desc, cmap, lo, hi) in enumerate(
        [
            ("Full FEM", "Speed", speed, 0, 0.75),
            ("Hyper-reduced DD-FEM", "Speed", speed, 0, 0.75),
            ("Velocity error", "Magnitude of the vector difference", "magma", 0, limit),
            ("DD-FEM vorticity", "Out-of-plane component", vort, -3, 3),
        ]
    ):
        x = 0.03 + j * 0.238
        cx = x + 0.113
        label(cx, 0.811, name, 15.5, ink, True, "center")
        label(cx, 0.777, desc, 11.5, dim, False, "center")
        ax = fig.add_axes([x, 0.328, 0.226, 0.426])
        ax.set(xlim=(-4.7, 4.7), ylim=(-5.7, 5.7), aspect="equal")
        ax.axis("off")
        art = ax.tripcolor(
            tri, facecolors=fields[j][0], cmap=cmap, vmin=lo, vmax=hi, rasterized=True
        )
        artists.append(art)
        ax.annotate(
            "",
            xy=(-4.54, 0),
            xytext=(-5.45, 0),
            arrowprops=dict(arrowstyle="-|>", lw=1.8, color=teal),
            annotation_clip=False,
        )
        cb = fig.colorbar(
            art,
            cax=fig.add_axes([x + 0.024, 0.305, 0.178, 0.012]),
            orientation="horizontal",
            ticks=np.linspace(lo, hi, 4 if j != 3 else 5),
            extend="both" if j == 3 else "neither",
        )
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=10, length=2, labelcolor=dim)
    label(0.035, 0.206, "Pressure at the first fork", 15, ink, True)
    label(0.302, 0.207, "Full FEM", 11.5, ink, True)
    label(0.39, 0.207, "●  DD-FEM", 11.5, orange, True)
    ax = fig.add_axes([0.066, 0.064, 0.424, 0.114])
    ax.plot(t, pressure[0], lw=2.5, color=ink)
    ax.scatter(
        t,
        pressure[1],
        s=19,
        color=orange,
        edgecolor="white",
        lw=0.5,
        zorder=3,
        clip_on=False,
    )
    cursor = ax.axvline(t[0], lw=1.5, color=teal)
    dot = ax.scatter(
        t[0],
        pressure[1][0],
        s=90,
        color=teal,
        edgecolor="white",
        zorder=4,
        clip_on=False,
    )
    ax.set(
        xlim=(t[0], t[-1]),
        xticks=np.linspace(t[0], t[-1], 5),
        ylim=(0, max(pressure[0]) * 1.15),
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    ax.tick_params(colors=dim, labelsize=10)
    label(0.54, 0.205, "Median online time", 15, ink, True)
    label(0.962, 0.205, "240 steps   /   6 runs per method", 11.5, dim, False, "right")
    label(
        0.54,
        0.137,
        f"{report['full']['median']:.3f} s  →  {report['reduced']['median']:.4f} s",
        21,
        ink,
        True,
    )
    label(0.962, 0.137, f"{report['speedup']:.2f}× faster", 20, teal, True, "right")
    label(
        0.54,
        0.084,
        f"Relative errors     {report['errors']['velocity']:.3%} velocity    /    {report['errors']['pressure']:.3%} pressure",
        13,
        dim,
    )
    label(
        0.54,
        0.039,
        f"Global unknowns     {report['full']['unknowns']:,}  →  {report['reduced']['unknowns']:,}",
        13,
        dim,
    )

    def draw(i):
        clock.set_text(f"Time   {t[i]:.2f}")
        cursor.set_xdata([t[i]] * 2)
        dot.set_offsets([[t[i], pressure[1][i]]])
        for art, field in zip(artists, fields):
            art.set_array(field[i])
        fig.canvas.draw()
        return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())

    return draw, len(t)


def main():
    out = Path("runs")
    folder = out / "frames"
    folder.mkdir(exist_ok=True)
    draw, count = renderer(out)
    images = []
    for i in range(count):
        im = draw(i)
        im.save(folder / f"{i:03d}.png")
        if i == 25:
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


if __name__ == "__main__":
    main()
