"""Plot and animate the converged steps, at true deformation scale."""

import json
import sys
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
import numpy as np
from model import OUT, mesh, PITCH

condensed = "--condensed" in sys.argv
hyper = condensed or "--hyper" in sys.argv
if hyper:
    OUT = OUT / "hyper"
method = "hyper" if hyper else "ddfem"
rule_path = OUT / "rule.npz"
if condensed:
    OUT = OUT / "condensed"
    method = "condensed"
report = json.loads((OUT / "benchmark.json").read_text())
n = max(map(int, report["tests"]))
r = report["tests"][str(n)]
states = np.load(OUT / f"fields_{n}.npz")
x, e = mesh(n)
navy, teal, muted = "#102D46", "#007972", "#465F73"
view = np.array([0.52, -1.0, 0.47])
view /= np.linalg.norm(view)
right = np.cross([0, 0, 1], view)
right /= np.linalg.norm(right)
proj = np.stack([right, np.cross(view, right)], axis=1)
faces, shades = [], []
for axis, shade in enumerate([0.7, 0.88, 1.0]):
    pair = np.moveaxis(np.arange(8).reshape(2, 2, 2), axis, 0).reshape(2, 4)[
        :, [0, 1, 3, 2]
    ]
    both = e[:, pair].reshape(-1, 4)
    _, first, count = np.unique(both, axis=0, return_index=True, return_counts=True)
    keep = first[(count == 1) & (first % 2 == int(view[axis] > 0))]
    faces.append(both[keep])
    shades.extend([shade] * len(keep))
faces, shades = np.vstack(faces), np.array(shades)
cmap = plt.get_cmap("viridis")
norm = Normalize(0, np.ceil(1000 * n * PITCH * r["peak_shortening_fraction"]))
fig = plt.figure(figsize=(16, 8.6), facecolor="white")


def text(x, y, label, size=15, color=navy, bold=False, ha="left"):
    return fig.text(
        x,
        y,
        label,
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
        ha=ha,
    )


text(0.04, 0.91, "Nonlinear compression of a 3D lattice", 30, bold=True)
text(
    0.04,
    0.854,
    f"Neo-Hookean solid   /   Trained on 8 cells   /   Tested on {n**3:,} cells under off-center loading",
    17,
    muted,
)
panels = []
for left, label, key in [
    (0.026, "Full FEM", "full"),
    (0.35, "Hyper-reduced DD-FEM" if hyper else "DD-FEM", method),
]:
    text(left + 0.155, 0.763, label, 20, bold=True, ha="center")
    text(
        left + 0.155,
        0.721,
        (
            f'{r["trace_free_dofs"]:,} global interface unknowns'
            if condensed and key == method
            else f'{r["free_dofs"][key]:,} free unknowns'
        ),
        14,
        muted,
        ha="center",
    )
    ax = fig.add_axes([left, 0.235, 0.31, 0.46])
    ax.set_aspect("equal")
    ax.axis("off")
    for p, lim in zip((x @ proj).T, (ax.set_xlim, ax.set_ylim)):
        lim(p.min() - 0.035 * n * PITCH, p.max() + 0.035 * n * PITCH)
    panels.append(ax)
bar = fig.colorbar(
    ScalarMappable(norm=norm, cmap=cmap),
    cax=fig.add_axes([0.138, 0.196, 0.41, 0.017]),
    orientation="horizontal",
)
bar.outline.set_visible(False)
bar.ax.tick_params(labelsize=12, colors=navy)
bar.set_label("Downward displacement (mm)   ·   True scale", fontsize=13, color=navy)
text(0.824, 0.763, "Compression response", 19, bold=True, ha="center")
chart = fig.add_axes([0.726, 0.34, 0.228, 0.343])
chart.spines[["top", "right"]].set_visible(False)
chart.set_xlabel("Nominal shortening (%)", fontsize=13, color=navy)
chart.set_ylabel("Vertical reaction (kN)", fontsize=13, color=navy)
chart.tick_params(labelsize=11, colors=muted)
chart.grid(axis="y", color="#DDE5E9")
strains = np.r_[0, [s["strain"] * 100 for s in r["steps"]["full"]]]
forces = {
    k: np.r_[0, [s["force_N"] / 1000 for s in r["steps"][k]]] for k in ("full", method)
}
chart.set(
    xlim=(-0.15, strains[-1] + 0.25),
    ylim=(-0.02 * forces["full"][-1], 1.1 * forces["full"][-1]),
)
(line,) = chart.plot([], [], color=navy, lw=2.6, label="Full FEM")
(points,) = chart.plot(
    [], [], marker="o", ls="", ms=8, mew=2, mfc="white", mec=teal, label="DD-FEM"
)
chart.legend(frameon=False, fontsize=12, loc="upper left")
step = text(0.84, 0.193, "", 16, teal, True, "center")
err = (r["relative_errors"][method] if hyper else r["relative_errors"])[-1]
speed = r[method + "_speedup_vs"]["full"] if hyper else r["speedup"]["total_s"]
text(
    0.04,
    0.042,
    f"Full ramp   {speed:.2f}× faster than FEM",
    17,
    teal,
    True,
)
text(
    0.405,
    0.042,
    f'Final errors     {err["displacement"]:.3%} displacement     /     {err["reaction"]:.3%} reaction force',
    16,
    navy,
)


def draw(i):
    step.set_text(f"Nominal shortening   {strains[i]:.0f}%")
    for ax, key in zip(panels, ("full", method)):
        u = states[key][i - 1].reshape(-1, 3) if i else np.zeros_like(x)
        q = (x + u)[faces]
        order = np.argsort(q.mean(axis=1) @ view)
        colors = cmap(norm(-1000 * u[faces, 2].mean(axis=1)))[:, :3] * shades[:, None]
        if ax.collections:
            ax.collections[0].remove()
        ax.add_collection(
            PolyCollection(
                (q @ proj)[order],
                facecolors=colors[order],
                edgecolors="face",
                linewidths=0.25,
            )
        )
    for artist, key in zip((line, points), ("full", method)):
        artist.set_data(strains[: i + 1], forces[key][: i + 1])


draw(len(strains) - 1)
fig.savefig(OUT / "reaction.png", dpi=100)
if hyper:
    from itertools import product
    from model import Cell, Geometry

    chart.remove()
    for label in fig.texts:
        if label.get_text() == "Compression response":
            label.set_text("One cell beneath the load")
    cell = Cell()
    geom = Geometry(n, cell)
    idx = np.argmin(np.linalg.norm((geom.pos + 0.5) / n - [0.72, 0.38, 1], axis=1))
    nodes = geom.ids[idx].reshape(-1, 3)[:, 0] // 3
    np.testing.assert_allclose(
        x[nodes] - geom.pos[idx] * PITCH, cell.x * PITCH / cell.resolution, atol=1e-14
    )
    local = mesh(1)[1]
    signs = np.array(list(product((-1, 1), repeat=3)))
    shape = np.prod(1 + signs[:, None] * signs[None, :] / np.sqrt(3), axis=2) / 8
    active = np.load(rule_path)["weights"] > 0
    panel = fig.add_axes([0.68, 0.285, 0.285, 0.405])
    panel.set_aspect("equal")
    panel.axis("off")
    panel.set(xlim=(-0.72, 0.72), ylim=(-0.72, 0.72))
    inactive = panel.scatter([], [], s=16, color="#b8cbd9")
    samples = panel.scatter(
        [], [], s=24, color="#c55215", linewidth=0.35, edgecolors="white"
    )
    text(
        0.824,
        0.71,
        f"{active.sum()} of {len(active)} points sampled per cell",
        14,
        muted,
        ha="center",
    )
    text(
        0.824,
        0.265,
        "Orange points evaluate the nonlinear correction",
        12,
        "#a9430c",
        ha="center",
    )

    def draw_samples(i):
        u = (
            states[method][i - 1].reshape(-1, 3)[nodes]
            if i
            else np.zeros_like(x[nodes])
        )
        coords = x[nodes] + u
        pts = (shape @ coords[local]).reshape(-1, 3)
        planar = (pts - pts.mean(axis=0)) @ proj / PITCH
        inactive.set_offsets(planar[~active])
        samples.set_offsets(planar[active])

else:
    linear = json.loads((OUT / "linear_comparison.json").read_text())
    assert linear["cells_per_side"] == n
    chart.set_ylabel("Maximum x displacement (mm)", fontsize=13, color=navy)
    forces = {
        key: np.r_[0, 1000 * states[key][:, ::3].max(axis=1)]
        for key in ("full", method)
    }
    chart.set_ylim(-0.02 * forces["full"][-1], 1.1 * forces["full"][-1])
    chart.plot(
        strains,
        linear["linear_max_x_mm"] * strains / strains[-1],
        color="#bf5820",
        ls="--",
        lw=2,
        label="Linear FEM",
    )
    line.set_label("Nonlinear FEM")
    chart.legend(frameon=False, fontsize=12, loc="upper left")
with TemporaryDirectory() as folder:
    for i in range(len(strains)):
        draw(i)
        if hyper:
            draw_samples(i)
        fig.savefig(Path(folder) / f"{i:02d}.png", dpi=100)
    (OUT / "compression.png").write_bytes((Path(folder) / f"{i:02d}.png").read_bytes())
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-framerate",
            "2",
            "-i",
            folder + "/%02d.png",
            "-vf",
            "fps=24,tpad=stop_mode=clone:stop_duration=2",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-movflags",
            "+faststart",
            str(OUT / "compression.mp4"),
        ],
        check=True,
    )
