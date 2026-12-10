"""Orthographic surface views of the training geometry and transfer result."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
from compression import mesh

root = Path(__file__).resolve().parent / "results"
report = json.loads((root / "benchmark.json").read_text())["tests"]["10"]
fields = np.load(root / "fields_10.npz")
navy = "#102D46"
muted = "#485E72"
teal = "#007972"
fig = plt.figure(figsize=(16, 8.6), facecolor="white")
fig.text(
    0.043,
    0.913,
    "Linear compression of a 3D lattice",
    fontsize=32,
    weight="bold",
    color=navy,
)
fig.text(
    0.044,
    0.862,
    "A shared basis trained on 8 cells predicts the response of 1,000 cells under off-center compression.",
    fontsize=16,
    color=muted,
)
cmap = plt.get_cmap("viridis")
norm = Normalize(0, 150)
view = np.array([0.68, -1, 0.57])
view /= np.linalg.norm(view)
right = np.cross([0, 0, 1], view)
right /= np.linalg.norm(right)
up = np.cross(view, right)
proj = np.stack([right, up], axis=1)


def surface(n):
    xyz, e = mesh(n)
    index = np.arange(8).reshape(2, 2, 2)
    polys = []
    shade = []
    for axis, brightness in enumerate([0.67, 0.85, 1.0]):
        face = np.moveaxis(index, axis, 0).reshape(2, 4)[:, [0, 1, 3, 2]]
        both = e[:, face].reshape(-1, 4)
        _, first, count = np.unique(both, axis=0, return_index=True, return_counts=True)
        keep = first[(count == 1) & (first % 2 == int(view[axis] > 0))]
        polys.append(both[keep])
        shade.extend([brightness] * len(keep))
    return xyz, np.vstack(polys), np.array(shade)


def draw(box, geometry, u=None):
    x, conn, shade = geometry
    points = x if u is None else x + 100 * u
    q = points[conn]
    order = np.argsort(q.mean(axis=1) @ view)
    color = (
        np.tile([0.22, 0.61, 0.73], (len(conn), 1))
        if u is None
        else cmap(norm(-u[conn, 2].mean(axis=1) * 1e6))[:, :3]
    )
    color *= shade[:, None]
    ax = fig.add_axes(box)
    ax.set_aspect("equal")
    ax.axis("off")
    a = q @ proj
    ax.add_collection(
        PolyCollection(
            a[order],
            facecolors=color[order],
            edgecolors="face",
            linewidths=0.3,
            antialiased=True,
        )
    )
    for points, lim in zip(a.transpose(2, 0, 1), (ax.set_xlim, ax.set_ylim)):
        margin = 0.012 * np.ptp(points)
        lim(points.min() - margin, points.max() + margin)


small = surface(2)
large = surface(10)
np.testing.assert_allclose(large[0], fields["xyz"], atol=1e-15)
draw([0.046, 0.40, 0.21, 0.31], small)
for center, label, text in [
    (0.151, "Training geometry", "2 × 2 × 2 cells"),
    (0.44, "Full FEM", "330,297 free unknowns"),
    (0.793, "DD-FEM", "34,597 free unknowns"),
]:
    fig.text(center, 0.785, label, ha="center", fontsize=19, weight="bold", color=navy)
    fig.text(center, 0.75, text, ha="center", fontsize=13, color=muted)
draw([0.275, 0.319, 0.33, 0.405], large, fields["full"][1])
draw([0.628, 0.319, 0.33, 0.405], large, fields["ddfem"][1])
fig.text(
    0.151, 0.35, "18 loading cases", ha="center", fontsize=14, weight="bold", color=teal
)
fig.text(0.151, 0.313, "216 interface snapshots", ha="center", fontsize=12, color=muted)
ax = fig.add_axes([0.332, 0.270, 0.57, 0.015])
cb = fig.colorbar(
    ScalarMappable(norm, cmap),
    cax=ax,
    orientation="horizontal",
    ticks=[0, 30, 60, 90, 120, 150],
)
cb.outline.set_visible(False)
cb.ax.tick_params(length=0, colors=muted, labelsize=11)
fig.text(
    0.617,
    0.200,
    "Downward displacement (µm)   •   deformation magnified 100×",
    ha="center",
    color=muted,
    fontsize=12,
)
fig.add_artist(
    plt.Line2D(
        [0.04, 0.96],
        [0.167, 0.167],
        color="#CBD6DD",
        linewidth=1,
        transform=fig.transFigure,
    )
)
err = report["ddfem"]["cases"]["eccentric"]
for x, value, description in [
    (0.148, f"{report['full']['fresh_over_dd']:.2f}×", "speedup incl. factorization"),
    (0.384, f"{report['full']['repeat_over_dd']:.2f}×", "speedup with factor reuse"),
    (0.623, f"{100*err['displacement']:.4f}%", "relative displacement error"),
    (0.857, f"{100*err['reaction']:.5f}%", "relative reaction force error"),
]:
    fig.text(x, 0.087, value, ha="center", fontsize=26, weight="bold", color=teal)
    fig.text(x, 0.045, description, ha="center", fontsize=12, color=navy)
fig.savefig(root / "compression.png", dpi=150)


def movie():
    """Scale the two computed linear solutions along a quasistatic load ramp."""
    from matplotlib.animation import FFMpegWriter

    x, conn, shade = large
    panels = fig.axes[1:3]
    for ax in panels:
        for part, lim, read in zip(
            (x @ proj).T, (ax.set_xlim, ax.set_ylim), (ax.get_xlim, ax.get_ylim)
        ):
            lo, hi = read()
            lim(min(lo, part.min() - 0.002), max(hi, part.max() + 0.002))
    label = fig.text(0.151, 0.262, "", ha="center", color=navy, fontsize=12)
    writer = FFMpegWriter(
        fps=12,
        codec="libx264",
        extra_args=["-pix_fmt", "yuv420p", "-crf", "17", "-movflags", "+faststart"],
    )
    with writer.saving(fig, str(root / "compression.mp4"), dpi=100):
        for j in range(37):
            load = (1 - np.cos(np.pi * j / 36)) / 2
            for ax, key in zip(panels, ("full", "ddfem")):
                u = fields[key][1] * load
                poly = (x + 100 * u)[conn]
                order = np.argsort(poly.mean(axis=1) @ view)
                values = -u[conn, 2].mean(axis=1) * 1e6
                colors = cmap(norm(values))[:, :3] * shade[:, None]
                layer = ax.collections[0]
                layer.set_verts((poly @ proj)[order])
                layer.set_facecolors(colors[order])
            label.set_text(f"Applied displacement   {load:.0%}")
            for _ in range(10 if j == 36 else 1):
                writer.grab_frame()


if __name__ == "__main__":
    import sys

    if "--movie" in sys.argv:
        movie()
