"""Quasistatic compression of a fused 0/90 filament stack, in mm and N."""

from itertools import product
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "self_contact"))
from solid import Solid, block  # noqa: E402
from scipy import sparse  # noqa: E402
import ipctk as ipc  # noqa: E402

PITCH = 0.54
RADIUS = 0.115
HALF_HEIGHT = 0.095
LAYERS = 6
FACES = np.array(
    [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
)


def geometry(refine, *, width_cells=None, span_cells=None, depth_cells=None):
    # Cut a representative cell on symmetry planes in both horizontal directions.
    # Crossing filaments share a square mesh patch on the flattened crown.
    # Match the axial subdivision on each flattened crown to the width
    # subdivision of its perpendicular neighbour. The weld stays conforming.
    across = refine if width_cells is None else width_cells
    along = 2 * refine if span_cells is None else span_cells
    depth = 4 * refine if depth_cells is None else depth_cells
    if min(across, along, depth) < 1:
        raise ValueError("All cell counts must be positive")
    width = PITCH / 2
    cap = np.sqrt(RADIUS**2 - HALF_HEIGHT**2)
    cuts = np.array([0, cap, width / 2, width - cap, width])
    s = np.concatenate(
        [
            np.linspace(a, b, along + 1)[:-1]
            if i in (1, 2)
            else np.linspace(a, b, across + 1)[:-1]
            for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:]))
        ]
        + [[width]]
    )
    angle = np.linspace(
        -np.arcsin(HALF_HEIGHT / RADIUS),
        np.arcsin(HALF_HEIGHT / RADIUS),
        depth + 1,
    )
    points = []
    lookup = {}
    conn = []
    tags = []
    for k in range(LAYERS):
        ijk, local = block((len(s) - 1, across, len(angle) - 1))
        i, j, z_index = ijk.T
        a = s[i]
        b = j / across * RADIUS * np.cos(angle[z_index])
        z = (2 * k + 1) * HALF_HEIGHT + RADIUS * np.sin(angle[z_index])
        if k % 2 == 0:
            xyz = np.column_stack((a, b, z))
        elif k % 4 == 1:
            xyz = np.column_stack((b, a, z))
            local = local[:, [2, 3, 0, 1, 6, 7, 4, 5]]  # maintain right-handed bricks
        else:
            xyz = np.column_stack((width - b, a, z))
        ids = []
        for pt in xyz:
            key = tuple(np.round(pt, 12))
            if key not in lookup:
                lookup[key] = len(points)
                points.append(pt)
            ids.append(lookup[key])
        conn.extend(np.asarray(ids)[local])
        tags.extend([k] * len(local))
    x = np.array(points)
    e = np.array(conn, dtype=np.int32)
    tags = np.array(tags)
    faces = e[:, FACES].reshape(-1, 4)
    _, first, inv, count = np.unique(
        np.sort(faces, axis=1),
        axis=0,
        return_counts=True,
        return_index=True,
        return_inverse=True,
    )
    assert count.max() == 2
    last = np.argsort(inv.ravel(), kind="stable")[np.cumsum(count) - 1]
    i, j = first[count == 2] // 6, last[count == 2] // 6
    graph = coo_matrix((np.ones_like(i), (i, j)), shape=(len(e), len(e)))
    assert connected_components(graph, directed=False)[0] == 1
    ports = i[tags[i] != tags[j]]
    assert len(ports) == (LAYERS - 1) * across**2
    ext = first[count == 1]
    q = faces[ext]
    owner = tags[ext // 6]
    cut = np.array(
        [
            np.isclose(x[q, axis], v, atol=1e-12).all(1)
            for axis in (0, 1)
            for v in (0, width)
        ]
    ).T
    return x, e, q, owner, cut


class FlatFrame:
    """Two rigid planes with nonnegative nodal multipliers."""

    def wall(self, y, depth, hessian):
        # Positive violation is inward on both planes. The multipliers are compressive.
        violation = np.stack((y[:, 2] - (self.height - depth), -y[:, 2]))
        force = np.maximum(self.dual + self.ktool * violation, 0.0)
        energy = np.sum((force - self.dual) * (force + self.dual)) / (2 * self.ktool)
        grad = np.zeros_like(y)
        grad[:, 2] = force[0] - force[1]
        K = None
        if hessian:
            diag = np.zeros_like(y)
            diag[:, 2] = self.ktool * np.sum(force > 0, axis=0)
            K = sparse.diags(diag.ravel(), format="csr")
        return (
            energy,
            grad.ravel(),
            K,
            force[0],
            max(0.0, violation[0].max()),
            force[1].sum(),
        )

    def equilibrium(self, previous, depth, trial):
        saved = self.dual.copy()
        u = previous
        try:
            for outer in range(getattr(self, "max_platen_iterations", 24)):
                u, info, it, residual, f = self.solve(u, depth, trial)
                z = (self.x + u.reshape(-1, 3))[self.nodes, 2]
                violation = np.stack((z - (self.height - depth), -z))
                new = np.maximum(0.0, self.dual + self.ktool * violation)
                error = np.max(np.abs(new - self.dual)) / self.ktool
                self.dual = new
                if error < 2e-8:
                    return u, info, residual, f, error, outer + 1
            raise RuntimeError("plane contact multipliers did not converge")
        except (RuntimeError, ValueError):
            self.dual = saved
            raise


class Woodpile(FlatFrame):
    def __init__(self, refine=1):
        self.x, self.e, self.quads, self.face_layers, self.cut = geometry(refine)
        self.body = Solid(self.x, self.e)
        phys = self.quads[~self.cut.any(axis=1)]
        self.nodes, ix = np.unique(phys, return_inverse=True)
        ix = ix.reshape(-1, 4)
        self.tri = np.asfortranarray(
            np.vstack([ix[:, [0, 1, 2]], ix[:, [0, 2, 3]]]), dtype=np.int32
        )
        self.edges = np.asfortranarray(
            np.unique(
                np.sort(self.tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1),
                axis=0,
            ),
            dtype=np.int32,
        )
        self.cm = ipc.CollisionMesh(self.x[self.nodes], self.edges, self.tri)
        self.dofs = (3 * self.nodes[:, None] + np.arange(3)).ravel()
        fix = [
            3 * np.flatnonzero(np.isclose(self.x[:, axis], v, atol=1e-12)) + axis
            for axis in (0, 1)
            for v in (0, PITCH / 2)
        ]
        self.free = np.setdiff1d(np.arange(self.x.size), np.concatenate(fix))
        self.height = float(self.x[:, 2].max())
        self.dual = np.zeros((2, len(self.nodes)))
        self.dhat = 0.0015
        self.B = ipc.BarrierPotential(self.dhat, 30 / self.dhat**3)
        self.ktool = 4e4
        # Bound det(dy/dxi) throughout each trilinear brick by its Bernstein coefficients.
        signs = 2 * np.array(list(product((0, 1), repeat=3))) - 1
        self.grad = []
        for q in product((-1, 0, 1), repeat=3):
            b = 1 + signs * np.array(q)
            self.grad.append(signs * b[:, [1, 2, 0]] * b[:, [2, 0, 1]] / 8)
        self.ref_bounds = self.bounds(self.x)
        assert self.ref_bounds[0].min() > 0

    def bounds(self, y):
        det = np.linalg.det(
            y[self.e].transpose(0, 2, 1)[None] @ np.asarray(self.grad)[:, None]
        ).reshape(3, 3, 3, -1)
        T = np.array([[1, 0, 0], [-0.5, 2, -0.5], [0, 0, 1]])
        c = np.einsum("ai,bj,ck,ijke->abce", T, T, T, det)
        return c.min(axis=(0, 1, 2)), c.max(axis=(0, 1, 2))
