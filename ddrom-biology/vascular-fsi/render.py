"""Render saved FSI fields. The mesh deformation here is solely for display."""

import json
import shutil
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import Normalize
from PIL import Image
from scipy import sparse as sp
from scipy.sparse.linalg import splu

from benchmark import OUT, cases
from fsi import elements, rotation

INK = "#132f46"
TEAL = "#00796e"
RED = "#c54925"
plt.rcParams.update(
    {
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "font.size": 12,
    }
)
MAG = 2.5


def warp(w, d):
    """Harmonically interpolate moving walls with the openings held fixed."""
    g = w.element.grid
    n = len(g.xy)
    a = g.tri.ravel()
    b = np.roll(g.tri, -1, axis=1).ravel()
    adj = sp.coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)).tocsr()
    adj += adj.T
    i, j = adj.nonzero()
    inside = np.setdiff1d(np.unique(a), i[adj[i, j].A1 == 1])
    L = sp.diags(adj.sum(axis=1).A1) - adj
    v = np.zeros((n, len(d), 2))
    v[w.nodes] = d.T[:, :, None] * w.normal[:, None]
    rhs = -(L[inside] @ v.reshape(n, -1))
    v[inside] = (
        splu(L[inside][:, inside].tocsc()).solve(rhs).reshape(len(inside), len(d), 2)
    )
    xy = g.xy + MAG * v.transpose(1, 0, 2)
    q = xy[:, g.tri]
    if np.min(np.linalg.det(q[:, :, 1:] - q[:, :, :1])) <= 0:
        raise ValueError("Reduce display magnification")
    return xy


def geometry(walls, data):
    layout, mats = cases()["localized"]
    tri, edges, stress, rest = [], [], [], []
    coords = [[], []]
    velocities = [[], []]
    a = b = c = 0
    for (kind, origin, turn), mat in zip(layout, mats):
        w = walls[kind]
        g = w.element.grid
        R = rotation(turn).T
        rest.append(g.xy @ R + origin)
        tri.append(g.tri + c)
        edges.append(w.ends + c)
        for j, (U, D) in enumerate([("U", "D"), ("u", "d")]):
            field = data[U][:, a : a + len(w.element.mass)].reshape(len(data[U]), -1, 2)
            velocities[j].append(field[:, g.edges].mean(axis=2))
            d = data[D][:, b : b + w.length]
            coords[j].append(warp(w, d) @ R + origin)
        sig = np.zeros((len(d), len(g.xy)))
        sig[:, w.nodes] = w.operators(mat)[3] * d
        stress.append(sig[:, w.ends].mean(axis=2))
        a += len(w.element.mass)
        b += w.length
        c += len(g.xy)
    x, y = [np.hstack(q) for q in coords]
    u, v = [np.hstack(q) for q in velocities]
    norm = lambda t: np.linalg.norm(t, axis=-1)
    return (
        (x, y, y, x),
        np.vstack(rest),
        np.vstack(tri),
        np.vstack(edges),
        (norm(u), norm(v), np.hstack(stress), norm(u - v)),
    )


def trace(w, data, key):
    return data[key][:, : w.length][:, abs(w.xy[:, 0] - 1.42) < 0.29].mean(axis=1)


def movie(walls, report):
    with np.load(OUT / "localized.npz") as raw:
        data = {k: raw[k][-41:] for k in raw}
    time = data["times"]
    study = report["cases"]["localized"]
    coords, rest, tri, edges, fields = geometry(walls, data)
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor="#f5f8fa")
    fig.text(0.038, 0.93, "Pulsatile flow in compliant vessels", weight="bold", size=26)
    fig.text(
        0.039,
        0.883,
        f"Three bifurcations    /    Inlet wall stiffness up to 3×    /    Wall motion shown at {MAG:g}×    /    Dimensionless units",
        size=14,
    )
    clock = fig.text(0.955, 0.924, "", ha="right", size=20, color=TEAL, weight="bold")
    peak = max(fields[0].max(), fields[1].max())
    ranges = [
        (0, peak),
        (0, peak),
        (fields[2].min(), fields[2].max()),
        (0, fields[3].max()),
    ]
    artists = []
    for j, (title, cmap, limits) in enumerate(
        zip(
            [
                "Full FEM  ·  speed",
                "DD-FEM  ·  speed",
                "DD-FEM  ·  hoop stress",
                "Velocity error  |Δu|",
            ],
            ["viridis", "viridis", "plasma", "magma"],
            ranges,
        )
    ):
        x = 0.02 + 0.245 * j
        ax = fig.add_axes(
            [x, 0.395, 0.225, 0.435],
            aspect="equal",
            xlim=(-4.85, 4.85),
            ylim=(-5.96, 5.96),
        )
        ax.axis("off")
        ax.set_title(title, weight="bold", fontsize=15, pad=6)
        norm = Normalize(*limits)
        if j == 2:
            ax.add_collection(LineCollection(rest[edges], colors="#b7c7d2", lw=1))
            artist = LineCollection([], cmap=cmap, norm=norm, lw=5, capstyle="round")
            line = None
        else:
            artist = PolyCollection(
                [], cmap=cmap, norm=norm, edgecolors="none", antialiased=False
            )
            line = LineCollection([], colors=INK, lw=0.8, zorder=3)
            ax.add_collection(line)
        ax.add_collection(artist)
        artists.append((artist, line))
        cb = fig.colorbar(
            artist,
            cax=fig.add_axes([x + 0.025, 0.375, 0.175, 0.012]),
            orientation="horizontal",
            ticks=np.linspace(*limits, 4),
            format="%.3g",
        )
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0, labelsize=10)
    ax = fig.add_axes([0.072, 0.081, 0.50, 0.17], facecolor="white")
    w = walls["tube"]
    with np.load(OUT / "uniform.npz") as raw:
        base = trace(w, raw, "D")[-len(time) :]
    ax.plot(time, base, label="Uniform FEM", color="#57799c", lw=2.7)
    ax.plot(time, trace(w, data, "D"), label="Stiffened FEM", color=RED, lw=2.7)
    ax.plot(
        time,
        trace(w, data, "d"),
        "o",
        ms=4,
        mfc="white",
        mec=TEAL,
        label="Stiffened DD-FEM",
    )
    ax.set_xlim(time[0], time[-1])
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Time")
    ax.grid(axis="y", alpha=0.18)
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.24),
        ncol=3,
        fontsize=11,
    )
    fig.text(
        0.072,
        0.298,
        "Mean outward displacement at the stiffened inlet section",
        size=14,
        weight="bold",
    )
    cursor = ax.axvline(time[0], color=INK, alpha=0.7)
    fig.text(
        0.62,
        0.283,
        f"{study['speedup']:.1f}× faster online",
        color=TEAL,
        size=21,
        weight="bold",
    )
    fig.text(
        0.62,
        0.238,
        f"Full FEM   {study['full']['median']:.3f} s      /      DD-FEM   {study['reduced']['median']:.3f} s",
        size=14,
    )
    fig.text(
        0.62,
        0.175,
        "Relative space–time errors over three cycles",
        weight="bold",
        size=13,
    )
    for j, (name, val) in enumerate(
        zip(
            ["Velocity", "Pressure", "Displacement", "Hoop stress"],
            study["errors"].values(),
        )
    ):
        x = 0.62 + 0.18 * (j % 2)
        yy = 0.122 - 0.05 * (j // 2)
        fig.text(x, yy, name, size=13)
        fig.text(x + 0.145, yy, f"{val:.3%}", ha="right", weight="bold", size=13)
    frames = OUT / "frames"
    frames.mkdir(exist_ok=True)
    images = []
    for i, t in enumerate(time):
        clock.set_text(f"t = {t:.2f}")
        cursor.set_xdata([t, t])
        for j, (obj, line) in enumerate(artists):
            xy = coords[j][i]
            if line is None:
                obj.set_segments(xy[edges])
            else:
                obj.set_verts(xy[tri])
                line.set_segments(xy[edges])
            obj.set_array(fields[j][i])
        fig.canvas.draw()
        im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        im.save(frames / f"{i:03d}.png")
        if i == 26:
            im.save(OUT / "preview.png")
        images.append(
            im.resize((1120, 630), Image.Resampling.LANCZOS).quantize(
                240, dither=Image.Dither.NONE
            )
        )
    encode(images, OUT)


def encode(images, directory):
    frames = directory / "frames"
    images[0].save(
        directory / "wave.gif",
        save_all=True,
        append_images=images[1:],
        duration=180,
        loop=0,
        disposal=2,
    )
    if shutil.which("ffmpeg"):
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-framerate",
                "50/9",
                "-i",
                str(frames / "%03d.png"),
                "-frames:v",
                "41",
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "libx264",
                str(directory / "wave.mp4"),
            ],
            check=True,
        )


if __name__ == "__main__":
    report = json.loads((OUT / "results.json").read_text())
    movie(elements(report["n"], report["dt"], report["nu"]), report)
