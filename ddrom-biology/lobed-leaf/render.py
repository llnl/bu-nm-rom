"""Render actual equilibria and their sampled triangle centroids, without interpolation."""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from PIL import Image

from tissue import X, aspect, m, tri

rules = np.load("density_rules.npz")
w = rules["adaptive"]
lv = rules["levels"]
xy = np.load("optimized.npz")["centers"]
U = np.load("speed_fields.npz")["U"]
report = json.load(open("speed_results.json"))
ink = "#102e47"
colors = np.array(["#238676", "#4369a4", "#ca5129"])
counts = np.array([100, 112, 128])
base = xy[:, None, :] * [aspect, 1] + X
frames = []
for step, u in enumerate(U):
    fig = plt.figure(figsize=(13, 7), dpi=115, facecolor="white")
    fig.text(
        0.04,
        0.917,
        "Adaptive sampling in a five-lobed leaf",
        fontsize=24,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.04,
        0.855,
        "Each cell keeps its own sampling rule through all six pressure steps.",
        fontsize=14,
        color=ink,
    )
    ax = fig.add_axes([0.025, 0.14, 0.585, 0.66])
    ax.add_collection(
        PolyCollection(
            (base + u)[:, :m],
            facecolors=colors[lv],
            edgecolors="white",
            linewidths=0.19,
        )
    )
    ax.set(xlim=(-4, 134), ylim=(-3, 100), aspect="equal")
    ax.axis("off")
    for j, (pos, title) in enumerate(
        zip([(52, 47), (23, 16), (3, 46)], ["Interior", "Transition", "Stem"])
    ):
        c = np.argmin(np.sum((xy - pos) ** 2, axis=1) + 1e6 * (lv != j))
        ax.text(
            *(base[c] + u[c]).mean(0),
            str(j + 1),
            ha="center",
            va="center",
            weight="bold",
            fontsize=10,
            color="white",
            bbox=dict(boxstyle="circle,pad=.35", fc=ink, ec="white", lw=1.2),
        )
        a = fig.add_axes([0.608, 0.615 - 0.233 * j, 0.19, 0.196])
        a.axis("off")
        a.set_aspect("equal")
        cell = X + u[c]
        a.triplot(*cell.T, tri, lw=0.47, color="#bdcbd0")
        a.scatter(
            *cell[tri[w[c] > 0]].mean(1).T, s=6, c=colors[j], linewidths=0, zorder=3
        )
        a.text(
            *cell.mean(0),
            str(j + 1),
            ha="center",
            va="center",
            fontsize=14,
            weight="bold",
            color=ink,
        )
        fig.text(0.81, 0.728 - 0.233 * j, title, fontsize=14, weight="bold", color=ink)
        fig.text(
            0.81,
            0.68 - 0.233 * j,
            f"{counts[j]} points",
            fontsize=15,
            weight="bold",
            color=colors[j],
        )
        fig.text(
            0.81,
            0.64 - 0.233 * j,
            f"{sum(lv==j):,} cells in tier",
            fontsize=10.5,
            color=ink,
        )
    err = report["optimized"]["errors"][step]["displacement"] * 100
    fig.text(
        0.046,
        0.065,
        f"Pressure step {step+1} of 6",
        fontsize=14,
        weight="bold",
        color=ink,
    )
    fig.text(0.292, 0.065, f"{err:.3f}% displacement error", fontsize=14, color=ink)
    fig.text(
        0.635, 0.065, "Dots mark sampled triangle centers.", fontsize=12, color=ink
    )
    fig.canvas.draw()
    frames.append(
        Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    )
    plt.close(fig)
frames[-1].save("adaptive_density.png")
frames[0].save(
    "adaptive_density.gif",
    save_all=True,
    append_images=frames[1:],
    duration=[750] * 5 + [2100],
    loop=0,
    disposal=2,
)
