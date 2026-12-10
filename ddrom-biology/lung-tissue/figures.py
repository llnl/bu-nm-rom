"""Local training snapshots and a controlled comparison at fixed peak pressure."""

import json

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure

from alveoli import RIM, Sheet, geometry, tri
from benchmark import PEAK, cavity, position, scenarios, trajectory, wall_fields
from render import DIM, INK, OUT, STRESS, TEAL, coords, draw_mesh, label
from train_lung import Fit, training_runs


def training():
    fig = Figure(figsize=(15, 7.4), dpi=110, facecolor="white")
    label(
        fig,
        0.04,
        0.909,
        "Learning wall deformation from nine air spaces",
        24,
        INK,
        True,
    )
    label(
        fig,
        0.04,
        0.849,
        "Three of 30 training clusters    /    Local full FEM at the higher of two pressure levels",
        14,
        DIM,
    )
    for i, (kinds, mu, p, run) in enumerate(training_runs(3)):
        x = 0.035 + i * 0.254
        label(fig, x + 0.11, 0.752, f"Cluster {i + 1}", 16, INK, True, "center")
        label(
            fig,
            x + 0.11,
            0.705,
            f"Wall stiffness   {mu.min():.2f}–{mu.max():.2f}×",
            12,
            DIM,
            False,
            "center",
        )
        stress, _ = wall_fields(kinds, mu, run[-1])
        im = draw_mesh(
            fig,
            [x, 0.23, 0.219, 0.45],
            coords(kinds, run[-1]),
            np.linalg.norm(stress, axis=-1),
            STRESS,
            0.25,
        )
        label(
            fig,
            x + 0.11,
            0.192,
            f"Pressure   {p.min():.3f}–{p.max():.3f}",
            12,
            INK,
            False,
            "center",
        )
    cb = fig.colorbar(
        im,
        cax=fig.add_axes([0.21, 0.089, 0.33, 0.018]),
        orientation="horizontal",
        extend="max",
    )
    cb.outline.set_visible(False)
    label(fig, 0.185, 0.085, "Wall stress", 12, INK, True, "right")
    label(fig, 0.881, 0.752, "Sampled triangles", 15, INK, True, "center")
    label(fig, 0.881, 0.705, "Nonlinear force", 12, DIM, False, "center")
    fit = Fit.load(OUT / "basis.npz")
    for k, (_, ids, _) in enumerate(fit.models):
        y = 0.49 - 0.213 * k
        ax = fig.add_axes([0.79, y, 0.106, 0.193])
        g = geometry(k)
        ax.triplot(*g.X.T, tri, color="#a2b7c6", lw=0.37)
        ax.scatter(*g.X[tri[ids]].mean(axis=1).T, s=6, c="#be4421", zorder=3)
        ax.set_aspect("equal")
        ax.axis("off")
        label(fig, 0.907, y + 0.088, f"{len(ids)} / 480", 11, TEAL, True)
    fig.savefig(OUT / "training.png")


def comparison():
    fig = Figure(figsize=(15, 7), dpi=110, facecolor="white")
    label(fig, 0.036, 0.91, "How local stiffening changes inflation", 24, INK, True)
    label(
        fig,
        0.037,
        0.849,
        "Same 256 air spaces and peak pressure   /   Full FEM   /   The outline marks the same 38 cells in each sheet",
        14,
        DIM,
    )
    kinds, mask, cases = scenarios()
    X = position(kinds)
    A0 = cavity(X)
    row = json.loads((OUT / "results.json").read_text())["cases"]
    cmap = ScalarMappable(norm=Normalize(0, 13), cmap="viridis")
    for j, name in enumerate(["healthy", "moderate", "localized"]):
        if j == 2:
            with np.load(OUT / "states.npz") as z:
                v = z["full"][10]
        else:
            v = trajectory(Sheet(kinds, cases[name]), np.linspace(0, PEAK, 6))[0][-1]
        gain = (cavity(X + v) / A0 - 1) * 100
        mean = np.average(gain[mask], weights=A0[mask])
        np.testing.assert_allclose(
            mean / 100, row[name]["full"]["patch_gain_at_peak"], atol=1.0e-10
        )
        x = 0.035 + j * 0.31
        label(
            fig,
            x + 0.15,
            0.758,
            f"{[1, 2, 4][j]}× stiffness in the region",
            15,
            INK,
            True,
            "center",
        )
        ax = fig.add_axes([x, 0.18, 0.30, 0.54])
        ax.set(xlim=(-0.14, 16.14), ylim=(-0.14, 16.14), aspect="equal")
        ax.axis("off")
        xy = coords(kinds, v * 0)
        ax.add_collection(
            PolyCollection(xy[:, RIM], facecolor=cmap.to_rgba(gain), edgecolors="none")
        )
        for a in np.flatnonzero(mask):
            y0, x0 = divmod(a, 16)
            for dy, dx in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                if not mask[a + dy * 16 + dx]:
                    x1 = x0 + int(dx == 1)
                    y1 = y0 + int(dy == 1)
                    ax.plot(
                        [x1, x1 + abs(dy)], [y1, y1 + abs(dx)], color="#cf4923", lw=1.8
                    )
        label(
            fig,
            x + 0.15,
            0.12,
            f"{mean:.2f}% regional area gain",
            14,
            TEAL,
            True,
            "center",
        )
    cb = fig.colorbar(
        cmap,
        cax=fig.add_axes([0.415, 0.052, 0.342, 0.016]),
        orientation="horizontal",
        ticks=[0, 2, 4, 6, 8, 10, 12],
    )
    cb.outline.set_visible(False)
    label(fig, 0.39, 0.049, "Air-space area gain (%)", 12, INK, True, "right")
    fig.savefig(OUT / "stiffening.png")


if __name__ == "__main__":
    training()
    comparison()
