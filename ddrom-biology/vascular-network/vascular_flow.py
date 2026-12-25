"""Mixed finite elements for a dimensionless compliant vessel tree."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp
from scipy.linalg import orth
from scipy.optimize import nnls
from scipy.sparse.linalg import splu


@dataclass
class Tree:
    length: np.ndarray
    area: np.ndarray
    terminal: np.ndarray
    curves: np.ndarray | None = None

    def __post_init__(self):
        count = len(self.area)
        if count % 2 != 1 or any(
            x.shape != (count,) or not np.isfinite(x).all()
            for x in (self.area, self.length, self.terminal)
        ):
            raise ValueError("Expected matching finite arrays for a full binary tree")
        if (
            np.any(self.area <= 0)
            or np.any(self.length <= 0)
            or np.any(self.terminal < 0)
        ):
            raise ValueError(
                "Vessel area and length must be positive and resistance nonnegative"
            )


def balance(q):
    """Largest absolute flux imbalance across all saved times and forks."""
    forks = np.arange(q.shape[1] // 2)
    residual = q[:, forks, -1] - q[:, 2 * forks + 1, 0] - q[:, 2 * forks + 2, 0]
    return float(np.max(abs(residual), initial=0.0))


def tree(levels=6):
    """Breadth-first binary tree. Parameterize each centerline by arc length."""
    if not 1 <= levels <= 15:
        raise ValueError("Expected 1 to 15 levels for positive segment lengths")
    curves, lengths, areas, loads = [], [], [], []
    rng = np.random.default_rng(86)
    for j in range(2**levels - 1):
        depth = (j + 1).bit_length() - 1
        parent = (j - 1) // 2
        start = curves[parent][-1] if j else np.array([0.0, 0.0])
        end = start + [
            0.20 - 0.014 * depth,
            (1 if j % 2 else -1) * 0.47 / 2**depth if j else 0.0,
        ]
        t = np.linspace(0, 1, 257)[:, None]
        bend = 0.26 * (end[1] - start[1]) * np.sin(np.pi * t) if j % 3 else 0.0
        line = start + t * (end - start)
        line[:, 1:] += bend
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        lengths.append(arc[-1])
        curves.append(
            np.array([np.interp(t[:, 0] * arc[-1], arc, z) for z in line.T]).T
        )
        area = areas[parent] * rng.uniform(0.52, 0.63) if j else 1.0
        areas.append(area)
        loads.append(rng.uniform(1.4, 2.3) / area if depth == levels - 1 else 0.0)
    return Tree(*map(np.array, (lengths, areas, loads, curves)))


def pulse(t):
    phase = t % 1
    return (1 - np.exp(-5 * t)) * (
        0.48
        + 0.65 * np.sin(np.pi * phase) ** 2
        + 0.23 * np.sin(2 * np.pi * phase) * np.sin(np.pi * phase) ** 2
    )


def operators(n, basis=None, rule=None):
    h = np.ones(n + 1) / n
    h[[0, -1]] /= 2
    D = sp.diags([-np.ones(n), np.ones(n)], [0, 1], shape=(n, n + 1), format="csr")
    if basis is None:
        if rule is not None:
            raise ValueError("Quadrature requires a reduced basis")
        return sp.diags(h), D, None, None, h
    if (
        basis.ndim != 2
        or basis.shape[0] != n + 1
        or not 2 <= basis.shape[1] <= n + 1
        or not np.isfinite(basis).all()
        or not np.allclose(
            basis[[0, -1]], np.eye(2, basis.shape[1]), rtol=0, atol=1e-12
        )
    ):
        raise ValueError(
            "Basis must have two endpoint lifts and zero-trace interior modes"
        )
    # Derivatives of the flow basis span the compatible cell pressure space.
    grad = D @ basis
    P = orth(grad)
    ids, w = rule if rule is not None else (np.arange(n + 1), h)
    ids, w = np.asarray(ids), np.asarray(w)
    if (
        ids.ndim != 1
        or not ids.size
        or not np.issubdtype(ids.dtype, np.integer)
        or ids.min() < 0
        or ids.max() > n
        or np.unique(ids).size != ids.size
        or w.shape != ids.shape
        or not np.isfinite(w).all()
        or np.any(w <= 0)
    ):
        raise ValueError(
            "Quadrature requires unique valid indices and positive finite weights"
        )
    return (
        sp.csr_matrix(basis.T @ (h[:, None] * basis)),
        sp.csr_matrix(P.T @ grad),
        P,
        basis[ids],
        w[:, None] * basis[ids],
    )


class Solver:
    """Factor the coupled flow and junction system once per time step size."""

    def __init__(self, net, n, dt, basis=None, rule=None):
        if n < 1 or dt <= 0 or not np.isfinite(dt):
            raise ValueError("Cell count and time step must be positive")
        self.basis = basis
        M, D, self.P, self.V, self.W = operators(n, basis, rule)
        self.M, self.D = M, D
        a, length = net.area, net.length
        b, k = len(a), M.shape[0]
        self.b, self.k = b, k
        self.inertia = length / a / dt
        self.drag = 0.7 * length / a**2
        self.scale = dt * n / (0.22 * a * length)
        # Eliminate cell pressures. One multiplier per fork enforces flux balance.
        H = sp.kron(sp.diags(self.inertia + 0.8 * length / a**1.35), M, format="csr")
        H += sp.kron(sp.diags(self.scale), D.T @ D, format="csr")
        right = 1 if basis is not None else k - 1
        terminal = np.zeros((b, k))
        terminal[:, right] = net.terminal
        H += sp.diags(terminal.ravel())
        j = np.arange(b // 2)
        cols = np.column_stack([j * k + right, (2 * j + 1) * k, (2 * j + 2) * k])
        C = sp.csr_matrix(
            (np.tile([1.0, -1.0, -1.0], len(j)), (j.repeat(3), cols.ravel())),
            shape=(len(j), b * k),
        )
        A = sp.bmat([[H, C.T], [C, None]], format="csc") if len(j) else H.tocsc()
        self.solve = splu(A).solve
        self.size = A.shape[0]

        # Keep the repeated local products dense only for the small POD spaces.
        if basis is not None:
            self.M, self.D = M.toarray(), D.toarray()
            self.V = self.V.T.copy()

    def run(self, inlet, save=1, outlet=None):
        """Advance from rest, then decode the saved states in one batch."""
        if not isinstance(save, (int, np.integer)) or save < 1:
            raise ValueError("Output stride must be a positive integer")
        if outlet is not None and (self.b != 1 or len(outlet) != len(inlet)):
            raise ValueError(
                "Outlet drive requires a single tube and matching inlet history"
            )
        b, k = self.b, self.k
        q = np.zeros((b, k))
        p = np.zeros((b, self.D.shape[0]))
        rhs = np.zeros(self.size)
        r = rhs[: b * k].reshape(b, k)
        Q = np.empty((len(inlet) // save, b, k))
        P = np.empty((len(inlet) // save, b, p.shape[1]))
        inertia, drag, scale = (
            v[:, None] for v in (self.inertia, self.drag, self.scale)
        )
        if self.basis is None:
            mass = inertia * self.W
            friction = drag * self.W
        for i, value in enumerate(inlet):
            if self.basis is None:
                # Apply the diagonal mass and signed cell differences directly.
                np.multiply(q, mass, out=r)
                r[:, 1:] += p
                r[:, :-1] -= p
                r -= friction * (q * abs(q))
            else:
                np.matmul(q, self.M, out=r)
                r *= inertia
                r += p @ self.D
                sample = q @ self.V
                r -= drag * ((sample * abs(sample)) @ self.W)
            r[0, 0] += value
            if outlet is not None:
                r[0, -1 if self.basis is None else 1] -= outlet[i]
            q = self.solve(rhs)[: b * k].reshape(b, k)
            if self.basis is None:
                p -= scale * (q[:, 1:] - q[:, :-1])
            else:
                p -= scale * (q @ self.D.T)
            if (i + 1) % save == 0:
                Q[i // save], P[i // save] = q, p
        if self.basis is None:
            return Q, P
        return Q @ self.basis.T, P @ self.P.T


def local_snapshots(n):
    """Local two-port solves with independent, smooth pressure drives."""
    rng = np.random.default_rng(11)
    t = np.arange(1, 321) / 160
    snapshots = []
    for _ in range(12):
        a = rng.uniform(0.04, 1.0)
        net = Tree(np.array([rng.uniform(0.12, 0.32)]), np.array([a]), np.array([0.0]))

        def drive():
            return pulse(t * rng.uniform(0.65, 1.6)) * rng.uniform(0.25, 1.1)

        q, _ = Solver(net, n, 1 / 160).run(drive(), 4, drive())
        snapshots.extend(q[:, 0])
    return np.array(snapshots).T


def train(n=256, rank=3, budget=8):
    """Fit the local flow space and a positive empirical quadrature rule."""
    if not 1 <= rank <= min(n - 1, 960) or not 1 <= budget <= n + 1:
        raise ValueError("Rank or sample budget exceeds the local discretization")
    Q = local_snapshots(n)
    x = np.linspace(0, 1, n + 1)
    lift = np.column_stack([1 - x, x])
    interior = Q - lift @ Q[[0, -1]]
    U = np.linalg.svd(interior[1:-1], full_matrices=False)[0][:, :rank]
    B = np.column_stack([lift, np.pad(U, ((1, 1), (0, 0)))])
    return B, fit_quadrature(Q, B, budget)


def fit_quadrature(Q, B, budget):
    """Match projected nonlinear drag moments by greedy nonnegative least squares."""
    n = Q.shape[0] - 1
    rank = B.shape[1] - 2
    modes = np.linalg.svd(Q * abs(Q), full_matrices=False)[0][:, : rank + 3]
    F = (B[:, :, None] * modes[:, None, :]).reshape(n + 1, -1).T
    h = np.ones(n + 1) / n
    h[[0, -1]] /= 2
    target = F @ h
    ids, residual = [], target.copy()
    norms = np.linalg.norm(F, axis=0)
    for _ in range(budget):
        score = F.T @ residual / norms
        score[ids] = -np.inf
        ids.append(int(score.argmax()))
        w = nnls(F[:, ids], target)[0]
        residual = target - F[:, ids] @ w
    return np.array(ids)[w > 0], w[w > 0]


def relative(x, ref, w=1.0):
    return float(np.sqrt(np.sum(w * (x - ref) ** 2) / np.sum(w * ref**2)))


def errors(net, reference, result):
    """Space-time relative errors weighted by vessel length and nodal mass."""
    Q, P = reference
    q, p = result
    a = net.area[:, None]
    w = net.length[:, None] / P.shape[-1]
    nodal = np.ones(Q.shape[-1])
    nodal[[0, -1]] /= 2
    ends = slice(len(net.area) // 2, None)  # Leaves in breadth-first order.
    return {
        "pressure": relative(p, P, w),
        "flow": relative(q, Q, w * nodal),
        "velocity": relative(q / a, Q / a, w * nodal),
        "outlet_flow": relative(q[:, ends, -1], Q[:, ends, -1]),
    }
