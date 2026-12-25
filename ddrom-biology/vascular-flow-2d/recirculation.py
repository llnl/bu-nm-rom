"""Full-FEM-only diagnostic of flow reversal in a single extended junction."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from vessels import Element, Full, mesh


def solve(n=20):
    dt, nu = 0.004, 0.009
    parts = {k: Element(mesh(k, n), dt, nu) for k in ["tube", "fork"]}
    layout = [
        ("tube", (-4.5, 0), 0),
        ("fork", (0, 0), 0),
        ("tube", (0, 1.5), 1),
        ("tube", (0, -1.5), -1),
    ]
    solver = Full(parts, layout)
    t = dt * np.arange(1, 1201)
    p = (1 - np.exp(-3 * t)) * (1.5 + 0.66 * np.sin(2 * np.pi * t / 1.6))
    U, _ = solver.run(np.column_stack([p, 0.05 * p, 0.16 * p]), 8)
    assert np.isfinite(U).all()
    offset = len(parts["tube"].mass)
    g = parts["fork"].grid
    return g, U[:, offset : offset + 2 * len(g.mid)].reshape(len(U), -1, 2), t[7::8]


def plot(g, V, times, out):
    n = len(g.ports[0])
    # Along a row of horizontal edges, integrate v_y from the left wall.
    # Discrete continuity gives the same streamfunction by any grid path.
    x = np.linspace(-0.5, 0.5, n + 1)
    y = np.linspace(0.5, 1.5, n + 1)
    rows = []
    for h in y:
        ids = np.flatnonzero(np.isclose(g.mid[:, 1], h) & (g.mid[:, 0] > -0.5))
        rows.append(ids[np.argsort(g.mid[ids, 0])])
    psi = np.pad(V[:, np.array(rows), 1].cumsum(axis=2) / n, ((0, 0), (0, 0), (1, 0)))
    i = np.unravel_index(psi.argmin(), psi.shape)[0]
    assert psi[i].min() < 0 and psi[i, :, -1].min() > 0
    np.testing.assert_allclose(psi[i, :, -1], psi[i, 0, -1], atol=1e-11)
    velocity = V[i, g.edges].mean(axis=1)
    fig = Figure(figsize=(12, 6.6), dpi=120, facecolor="white")
    ink = "#132e43"
    fig.text(
        0.05,
        0.92,
        "Flow reversal near the inner wall of a bifurcation",
        fontsize=21,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.05,
        0.862,
        f"Full FEM   /   Single junction   /   Viscosity 0.009   /   Time {times[i]:.3f}   /   Dimensionless units",
        fontsize=12,
        color=ink,
    )
    a, b = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.05, right=0.95, bottom=0.18, top=0.75, wspace=0.26)
    im = a.tripcolor(
        *g.xy.T, g.tri, facecolors=np.linalg.norm(velocity, axis=1), cmap="viridis"
    )
    a.set_aspect("equal")
    a.set_xlim(-1.55, 0.55)
    a.set_ylim(-1.52, 1.52)
    a.axis("off")
    a.add_patch(
        Rectangle((-0.5, 0.5), 0.5, 0.68, fill=False, edgecolor="#e84e25", lw=2)
    )
    a.set_title("Speed in the junction", fontsize=14, color=ink, weight="bold", pad=12)
    fig.colorbar(im, ax=a, shrink=0.85)
    b.set_title(
        "Axial velocity in the upper branch",
        fontsize=14,
        color=ink,
        weight="bold",
        pad=12,
    )
    im = b.tripcolor(
        *g.xy.T, g.tri, facecolors=velocity[:, 1], cmap="RdBu", vmin=-0.035, vmax=0.035
    )
    b.contour(
        x,
        y,
        psi[i],
        levels=[-0.0015, -0.001, -0.0005],
        colors=ink,
        linewidths=1,
        linestyles="solid",
    )
    b.contour(x, y, psi[i], levels=[0], colors="white", linewidths=2)
    b.set(xlim=(-0.5, 0), ylim=(0.5, 1.18), aspect="equal", xlabel="x", ylabel="y")
    fig.colorbar(im, ax=b, shrink=0.85, extend="both")
    fig.text(
        0.05,
        0.06,
        "Red indicates downward flow. Closed contours show a recirculation zone while net flow remains upward.",
        color=ink,
        fontsize=12,
    )
    fig.savefig(out / "recirculation.png")
    print("time, min streamfunction, net flux", times[i], psi[i].min(), psi[i, 0, -1])


if __name__ == "__main__":
    out = Path("runs")
    out.mkdir(exist_ok=True)
    plot(*solve(), out)
