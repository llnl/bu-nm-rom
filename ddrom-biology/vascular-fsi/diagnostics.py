"""Local FSI training snapshots and pressure probes along the upper branch."""

import json
from itertools import islice

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from benchmark import OUT, cases
from fsi import elements
from render import INK, RED, TEAL, trace
from training import moving_runs, wall_basis


def illustrate(walls, report):
    fig = plt.figure(figsize=(15, 8.5), facecolor="#f5f8fa")
    fig.text(
        0.05,
        0.92,
        "From local training to a branching vessel network",
        weight="bold",
        size=25,
    )
    fig.text(
        0.05,
        0.864,
        "Each shape contributes 240 moving-wall flow snapshots and 400 independent wall snapshots. The network is held out.",
        size=14,
    )
    for i, kind in enumerate(["tube", "bend", "fork"]):
        w = walls[kind]
        g = w.element.grid
        mode = wall_basis(w, report["dt"], 1)[:, 0]
        if mode.mean() < 0:
            mode = -mode
        # Fourth coupled training run, 20th saved frame.
        u = (
            next(islice(moving_runs(walls, kind, report["dt"]), 3, None))[19]
            .reshape(-1, 2)[g.edges]
            .mean(axis=1)
        )
        ax = fig.add_axes([0.05 + 0.31 * i, 0.576, 0.26, 0.211])
        ax.axis("off")
        ax.set_aspect("equal")
        ax.tripcolor(
            *g.xy.T,
            g.tri,
            facecolors=np.linalg.norm(u, axis=1),
            cmap="viridis",
            vmin=0,
            vmax=0.28,
        )
        moved = g.xy.copy()
        moved[w.nodes] += 0.16 * mode[:, None] / abs(mode).max() * w.normal
        ax.add_collection(LineCollection(moved[w.ends], colors=RED, lw=2))
        r, f, s = report["ranks"][kind]
        fig.text(
            0.18 + 0.31 * i,
            0.802,
            ["Straight vessel", "Bend", "Bifurcation"][i],
            weight="bold",
            size=16,
            ha="center",
        )
        fig.text(
            0.18 + 0.31 * i,
            0.538,
            f"{f} velocity modes   /   {r} wall modes   /   {s} samples",
            ha="center",
            size=11,
        )
    fig.text(
        0.5,
        0.483,
        "Color shows fluid speed at t = 1.20 (purple to yellow, 0–0.28). Orange shows the first wall mode scaled to a peak of 0.16.",
        ha="center",
        size=12,
    )
    data = np.load(OUT / "localized.npz")
    t = data["times"]
    layout, _ = cases()["localized"]
    ax = fig.add_axes([0.068, 0.106, 0.4, 0.27])
    b = 0
    for j, (kind, _, _) in enumerate(layout[:5]):
        e = walls[kind].element
        if j in (0, 2, 4):
            x = e.grid.xy[e.grid.tri].mean(axis=1)[:, 0]
            ids = np.where(abs(x - x.max() / 2) < 0.10)[0]
            for key in ["P", "p"]:
                v = np.average(data[key][:, b + ids], weights=e.area[ids], axis=1)
                c = [INK, TEAL, RED][j // 2]
                if key == "P":
                    ax.plot(
                        t,
                        v,
                        lw=2,
                        color=c,
                        label=["Inlet", "Upper bend", "Left terminal"][j // 2],
                    )
                else:
                    ax.plot(t[::2], v[::2], "o", mfc="white", mec=c, ms=4)
        b += len(e.area)
    ax.set_title("Pressure along the upper-left path", weight="bold", pad=10)
    ax.set_ylabel("Mean pressure")
    bx = fig.add_axes([0.565, 0.106, 0.4, 0.27])
    with np.load(OUT / "uniform.npz") as base:
        bx.plot(
            t, trace(walls["tube"], base, "D"), color=INK, label="Uniform FEM", lw=2
        )
    bx.plot(t, trace(walls["tube"], data, "D"), color=RED, label="Stiffened FEM", lw=2)
    bx.plot(
        t[::2],
        trace(walls["tube"], data, "d")[::2],
        "o",
        ms=4,
        mec=TEAL,
        mfc="white",
        label="DD-FEM",
    )
    bx.set_title("Wall motion near the inlet", weight="bold", pad=10)
    bx.set_ylabel("Mean displacement")
    for a in (ax, bx):
        a.spines[:].set_visible(False)
        a.set_xlim(0, 4.8)
        a.set_xlabel("Time")
        a.grid(alpha=0.17)
        a.legend(loc="upper center", ncol=3, fontsize=10, frameon=False)
        a.set_ylim(top=a.get_ylim()[1] * 1.18)
    fig.text(
        0.5,
        0.018,
        "Lines show full FEM. Open circles show hyper-reduced DD-FEM with a locally stiffened inlet. All quantities are dimensionless.",
        ha="center",
        size=11,
    )
    fig.savefig(OUT / "training.png", dpi=130)


if __name__ == "__main__":
    report = json.loads((OUT / "results.json").read_text())
    illustrate(elements(report["n"], report["dt"], report["nu"]), report)
