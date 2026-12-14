"""Verify the finite 8 x 8 benchmark and plot the common load path."""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
from render import PALETTE
from finite import OUT, FACES, HALF_HEIGHT, ipc, parallel_contact


def read(path):
    return json.loads(path.read_text())


class Surface:
    """Join four mirrored quadrants along their shared midplanes for surface checks."""

    def __init__(self, m):
        self.signs = np.array([[sx, sy, 1] for sx in (-1, 1) for sy in (-1, 1)])[
            :, None
        ]
        raw = (m.x[None] * self.signs).reshape(-1, 3)
        self.x, self.first, self.inverse = np.unique(
            raw.round(12), axis=0, return_index=True, return_inverse=True
        )
        self.inverse = self.inverse.ravel()
        q = m.e[:, FACES].reshape(-1, 4)
        _, i, count = np.unique(
            np.sort(q, axis=1), axis=0, return_index=True, return_counts=True
        )
        ext = i[count == 1]
        q = q[ext]
        exposed = ~np.any(np.all(np.isclose(m.x[q, :2], 0), axis=1), axis=1)
        self.q = self.inverse.reshape(4, -1)[:, q[exposed]].reshape(-1, 4)
        which = np.floor(
            m.x[m.e[ext[exposed] // 6], 2].mean(1) / (2 * HALF_HEIGHT)
        ).astype(int)
        self.colors = np.tile(PALETTE[which % 2], (4, 1))
        self.nodes, t = np.unique(self.q, return_inverse=True)
        t = t.reshape(-1, 4)
        tri = np.asfortranarray(
            np.vstack([t[:, [0, 1, 2]], t[:, [0, 2, 3]]]), dtype=np.int32
        )
        edges = np.asfortranarray(
            np.unique(
                np.sort(tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0
            ),
            dtype=np.int32,
        )
        self.cm = ipc.CollisionMesh(self.x[self.nodes], edges, tri)

    def points(self, y):
        raw = (y[None] * self.signs).reshape(-1, 3)
        pts = raw[self.first]
        np.testing.assert_allclose(pts[self.inverse], raw, atol=1e-10, rtol=0)
        return pts


def audit(
    name,
    m,
    surface,
    T=None,
    material_force=None,
    *,
    independent_search=False,
    endpoint=0.5,
):
    folder = OUT / name
    data = read(folder / "history.json")
    data["states"] = [r for r in data["states"] if r["strain"] <= endpoint]
    assert data["states"][-1]["strain"] == endpoint
    fields = {}
    onset = None
    previous = 0.0
    max_relative_imbalance = 0.0
    for i, r in enumerate(data["states"]):
        strain = round(r["strain"], 8)
        u = np.load(folder / f"u{i:03d}.npy")
        y = m.x + u
        points = surface.points(y)
        assert not ipc.has_intersections(surface.cm, points[surface.nodes])
        assert (m.bounds(y)[0] > 0).all()
        np.testing.assert_allclose(np.min(y[:, 2]), 0.0, atol=2.1e-8, rtol=0)
        np.testing.assert_allclose(
            np.max(y[:, 2]), m.height * (1 - strain), atol=2.2e-8, rtol=0
        )
        if T is not None:
            v = u.ravel()
            assert np.linalg.norm(T @ (T.T @ v) - v) < 1e-9 * max(1, np.linalg.norm(v))
        imbalance = abs(r["load_N"] - r["support_N"]) / max(1.0, r["load_N"])
        max_relative_imbalance = max(max_relative_imbalance, imbalance)
        if onset is None and r["parallel_stencils_in_quarter"]:
            onset = (previous, strain)
        previous = strain
        fields[strain] = (r, u)
    col = ipc.NormalCollisions()
    col.build(m.cm, y[m.nodes], m.dhat)
    count, gap, pairs = parallel_contact(m, u.ravel(), col)
    assert count > 0 and gap > 0
    if independent_search:
        assert [list(pair) for pair in pairs] == r["pairs"]
        np.testing.assert_allclose(
            gap, r["minimum_parallel_gap_mm"], atol=1e-12, rtol=0
        )
    else:
        assert count == r["parallel_stencils_in_quarter"]
    # Reassemble equilibrium using the converged unilateral plane multipliers.
    indexed_dual = folder / f"dual{len(data['states']) - 1:03d}.npy"
    dual = np.load(indexed_dual if indexed_dual.is_file() else folder / "dual.npy")
    assert dual.min() >= 0
    if material_force is None:
        _, f, _, _, _ = m.body.eval(u.ravel(), False)
    else:
        f = material_force(u.ravel())
    if getattr(m, "guard_enabled", False):
        from corner_guard import evaluate

        extra, force, _ = evaluate(m, u.ravel(), r["travel_mm"])
        assert np.isfinite(extra)
        if force is not None:
            f += force
    f[m.dofs] += m.B.gradient(col, m.cm, y[m.nodes])
    f[3 * m.nodes + 2] += dual[0] - dual[1]
    np.testing.assert_allclose(4 * dual[0].sum(), r["load_N"], rtol=1e-7)
    norm = np.linalg.norm(f[m.free] if T is None else T.T @ f) / max(1, dual[0].sum())
    assert norm < 2.05e-7 and max_relative_imbalance < 5e-5 and onset is not None
    return fields, dict(
        first_contact_bracket=onset,
        layer_pairs_at_last_load=pairs,
        surface_intersections=0,
        equilibria=len(fields),
        nonlinear_evaluations=sum(row["newton_evaluations"] for row in data["states"]),
        final_horizontal_extent_mm=np.ptp(points[:, :2], axis=0).tolist(),
        final_residual=float(norm),
        minimum_final_parallel_gap_mm=gap,
        max_relative_reaction_imbalance=max_relative_imbalance,
        online_s=r["online_s"],
        model_setup_s=data["model_setup_s"],
        phase_totals_s=data["phase_totals_s"],
        coordinates=data["coordinates"],
    )


def load_response(fem, rom, spec, coordinates):
    # Count each physical node once after reflecting the quarter about both midplanes.
    weights = np.sqrt(
        np.prod(1 + (np.abs(coordinates[:, :2]) > 1e-10).astype(int), axis=1)
    )[:, None]
    rows = []
    for strain in spec["requested_strains"]:
        key = round(strain, 8)
        (a, u), (b, v) = fem[key], rom[key]
        rows.append(
            dict(
                strain=strain,
                fem_N=a["load_N"],
                ddfem_N=b["load_N"],
                fem_s=a["online_s"],
                ddfem_s=b["online_s"],
                force_relative_error=b["load_N"] / a["load_N"] - 1 if strain else None,
                displacement_relative_error=float(
                    np.linalg.norm(weights * (v - u)) / np.linalg.norm(weights * u)
                )
                if strain
                else None,
            )
        )
    forces = np.array([[r["fem_N"], r["ddfem_N"]] for r in rows])
    return rows, float(
        np.linalg.norm(forces[:, 1] - forces[:, 0]) / np.linalg.norm(forces[:, 0])
    )
