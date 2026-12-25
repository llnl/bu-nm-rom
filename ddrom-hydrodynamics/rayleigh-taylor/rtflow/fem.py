"""Taylor–Hood FEM for horizontally periodic miscible Rayleigh–Taylor flow."""

import operator

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from skfem import Basis, BilinearForm, ElementTriP1, ElementTriP2, MeshTri, asm
from skfem.models.poisson import laplace, mass


@BilinearForm
def divergence_x(u, q, _):
    return q * u.grad[0]


@BilinearForm
def divergence_y(u, q, _):
    return q * u.grad[1]


def periodic_dofs(basis, nx, ny, fix_walls=False):
    """Map native FE nodes to x-fast periodic nodes and remove wall values."""
    nx_full = nx + 1
    x = basis.doflocs[0] * nx / (basis.mesh.p[0].max() - basis.mesh.p[0].min())
    y = basis.doflocs[1] * ny
    ix, iy = np.rint(x).astype(int), np.rint(y).astype(int)
    if (not np.allclose(ix, x, atol=1e-10, rtol=0.0)
            or not np.allclose(iy, y, atol=1e-10, rtol=0.0)
            or not np.array_equal(np.sort(iy * nx_full + ix), np.arange(nx_full * (ny + 1)))):
        raise ValueError("Expected a structured tensor grid of nodal DOFs")
    offset = int(fix_walls)
    columns = (iy - offset) * nx + ix % nx
    rows = np.flatnonzero((iy >= offset) & (iy <= ny - offset))
    shape = (basis.N, nx * (ny + 1 - 2 * offset))
    expansion = sp.csr_matrix((np.ones(rows.size), (rows, columns[rows])), shape=shape)
    indices = np.full(basis.N, shape[1], dtype=np.int32)
    indices[rows] = columns[rows]
    return expansion, indices


def regular_xy(nx, ny, width, offset=0):
    x, y = np.meshgrid(np.arange(nx) * (width / nx), np.arange(offset, ny + 1 - offset) / ny)
    return np.column_stack((x.ravel(), y.ravel()))


class ElementLoads:
    """Exact weak loads with pretabulated shape functions on affine triangles."""

    def __init__(self, velocity_basis, scalar_basis, velocity_dofs, scalar_dofs, n):
        self.velocity_size = int(velocity_dofs.max())
        self.scalar_size = scalar_dofs.max() + 1
        jacobians = np.moveaxis(np.rint(n * velocity_basis.mapping.A).astype(int), -1, 0)
        _, groups = np.unique(jacobians.reshape(-1, 4), axis=0, return_inverse=True)
        self.groups = []
        for group in range(groups.max() + 1):
            elems = np.flatnonzero(groups.ravel() == group)
            rep = elems[0]
            v_ids = velocity_dofs[velocity_basis.element_dofs[:, elems].T]
            c_ids = scalar_dofs[scalar_basis.element_dofs[:, elems].T]
            weights = velocity_basis.dx[rep]
            v = [field for (field,) in velocity_basis.basis]
            c = [field for (field,) in scalar_basis.basis]
            phi = np.stack([field[rep] for field in v])
            dx = np.stack([field.grad[0, rep] for field in v])
            dy = np.stack([field.grad[1, rep] for field in v])
            psi = np.stack([field[rep] for field in c])
            psi_x = np.stack([field.grad[0, rep] for field in c])
            psi_y = np.stack([field.grad[1, rep] for field in c])
            # Shape and gradient are separated for interpolation and packed for GEMM.
            tab = np.concatenate((phi, dx, dy), axis=1)
            integrals = tuple(np.ascontiguousarray((t * weights).T) for t in (phi, dx, dy, psi_x, psi_y))
            self.groups.append((v_ids, c_ids, tab, psi, integrals))

    def __call__(self, u, c):
        nu = self.velocity_size
        velocity = np.zeros((2, nu + 1))
        velocity[:, :-1] = u.reshape(2, nu)
        weak_u = np.zeros_like(velocity)
        weak_c = np.zeros(self.scalar_size)
        for v_ids, c_ids, tab, psi, integrals in self.groups:
            uf, ux, uy = np.split(velocity[0, v_ids] @ tab, 3, axis=1)
            vf, vx, vy = np.split(velocity[1, v_ids] @ tab, 3, axis=1)
            cf = c[c_ids] @ psi
            w_phi, w_dx, w_dy, w_psi_x, w_psi_y = integrals
            uv = uf * vf
            momentum_x = ((uf * ux + vf * uy) @ w_phi - (uf * uf) @ w_dx - uv @ w_dy) * 0.5
            momentum_y = ((uf * vx + vf * vy) @ w_phi - uv @ w_dx - (vf * vf) @ w_dy) * 0.5
            scalar = -((uf * cf) @ w_psi_x + (vf * cf) @ w_psi_y)
            mult = v_ids.ravel()
            weak_u[0] += np.bincount(mult, momentum_x.ravel(), minlength=nu + 1)
            weak_u[1] += np.bincount(mult, momentum_y.ravel(), minlength=nu + 1)
            weak_c += np.bincount(c_ids.ravel(), scalar.ravel(), minlength=self.scalar_size)
        return weak_u[:, :-1].ravel(), weak_c


class FEM:
    """Uniform square cells split into triangles, with P2/P1/P1 fields.

    ``u`` stores the x and y velocity components consecutively. Each component
    and each scalar are ordered row-major in y and then x, with only one copy
    of a periodic node. Velocity vectors omit the two homogeneous wall rows.
    ``B`` is the positive divergence operator and ``G`` is vertical coupling
    with a positive sign. The physical acceleration is ``-gprime`` times the
    concentration fluctuation about its horizontal mean. Dynamic pressure has
    the vertical hydrostatic head removed, and has a spatial mean of zero.
    """

    def __init__(self, n, width=1, nu=0.001, kappa=0.001, gprime=1.0):
        self.n = operator.index(n)
        self.width = operator.index(width)
        self.height = 1.0
        self.nx, self.ny = self.n * self.width, self.n
        self.nu, self.kappa, self.gprime = float(nu), float(kappa), float(gprime)
        if self.n < 2 or self.width < 1 or not np.all(np.isfinite((nu, kappa, gprime))) or min(nu, kappa) < 0:
            raise ValueError("Expected n >= 2, width >= 1, and finite physical parameters with nonnegative diffusivities")
        nx, ny = self.nx, self.ny
        self.mesh = MeshTri.init_tensor(np.linspace(0.0, self.width, nx + 1), np.linspace(0.0, 1.0, ny + 1))
        self.V = self.basis_u = Basis(self.mesh, ElementTriP2(), intorder=6)
        self.Q = self.C = self.basis_p = self.basis_c = self.V.with_element(ElementTriP1())
        self.Pv, vel_ids = periodic_dofs(self.V, 2 * nx, 2 * ny, fix_walls=True)
        self.Pp, c_ids = periodic_dofs(self.C, nx, ny)
        self.Pc = self.Pp
        self.u_expand = sp.block_diag((self.Pv, self.Pv), format="csr")
        self.p_expand = self.c_expand = self.Pc
        self.u_xy = regular_xy(2 * nx, 2 * ny, self.width, offset=1)
        self.p_xy = self.c_xy = regular_xy(nx, ny, self.width)

        def project(matrix, trial, test):
            return (test.T @ matrix.tocsr() @ trial).tocsr()

        mv = project(asm(mass, self.V), self.Pv, self.Pv)
        kv = project(asm(laplace, self.V), self.Pv, self.Pv)
        self.Mu = sp.block_diag((mv, mv), format="csr")
        self.Ku = sp.block_diag((kv, kv), format="csr")
        self.Mp = self.Mc = project(asm(mass, self.C), self.Pc, self.Pc)
        self.Kc = project(asm(laplace, self.C), self.Pc, self.Pc)
        self.B = sp.hstack([project(asm(form, self.V, self.Q), self.Pv, self.Pp)
                            for form in (divergence_x, divergence_y)], format="csr")
        vertical = project(asm(mass, self.C, self.V), self.Pc, self.Pv)
        self.G = sp.vstack((sp.csr_matrix(vertical.shape), vertical), format="csr")
        self.pressure_weights = self.scalar_weights = np.asarray(self.Mc.sum(axis=1)).ravel()
        self._loads = ElementLoads(self.V, self.C, vel_ids, c_ids, n)
        self._factors = {}

    def initial(self, modes=((1, 0.01, 0.0),), delta=0.04, center=0.5):
        """Start from rest and a smooth, displaced concentration interface."""
        if not np.isfinite(delta) or delta <= 0.0 or not np.isfinite(center) or not 0.0 < center < 1.0:
            raise ValueError("Expected a positive interface thickness and a center inside the domain")
        x, y = self.c_xy.T
        displacements = np.zeros_like(x)
        for mode, amplitude, phase in modes:
            if operator.index(mode) < 1 or not np.isfinite(amplitude) or not np.isfinite(phase):
                raise ValueError("Expected positive integer modes and finite amplitudes and phases")
            displacements += amplitude * np.cos(2.0 * np.pi * mode * x / self.width + phase)
        c = 0.5 * np.tanh((y - center - displacements) / delta)
        return np.zeros(self.Mu.shape[0]), c

    def u_to_full(self, u):
        return (self.u_expand @ u).reshape(2, self.V.N)

    def p_to_full(self, p):
        return self.Pp @ p

    def c_to_full(self, c):
        return self.Pc @ c

    def u_grid(self, u):
        interior = u.reshape(2, 2 * self.ny - 1, 2 * self.nx)
        return np.pad(interior, ((0, 0), (1, 1), (0, 0)))

    def c_grid(self, c):
        return c.reshape(self.ny + 1, self.nx)

    def buoyant_concentration(self, c):
        # In the continuous weak equations, horizontally uniform buoyancy is
        # a pure gradient. Remove it before P1 pressure discretization to
        # preserve an exactly hydrostatic background on the discrete mesh.
        rows = self.c_grid(c)
        return (rows - rows.mean(axis=1, keepdims=True)).ravel()

    def mass(self, c):
        return float(self.scalar_weights @ c)

    def weak_divergence(self, u):
        return float(np.linalg.norm(self.B @ u, ord=np.inf))

    def loads(self, u, c):
        """Skew momentum and conservative scalar loads on the left-hand side."""
        return self._loads(u, c)

    def _linear_solvers(self, alpha, dt):
        key = alpha, dt
        if key not in self._factors:
            pressure_operator = self.B[1:, :]
            momentum = (alpha / dt) * self.Mu + self.nu * self.Ku
            saddle = sp.bmat(((momentum, -pressure_operator.T), (pressure_operator, None)), format="csc")
            transport = ((alpha / dt) * self.Mc + self.kappa * self.Kc).tocsc()
            self._factors[key] = splu(saddle), splu(transport)
        return self._factors[key]

    def march(self, dt, T, save_every, initial):
        """Yield (time, velocity, concentration, pressure) using IMEX Euler/BDF2."""
        dt, T = float(dt), float(T)
        save_every = operator.index(save_every)
        if not np.isfinite(dt) or not np.isfinite(T) or dt <= 0.0 or T < dt or save_every < 1:
            raise ValueError("Expected positive dt, T >= dt, and a positive save stride in steps")
        steps = round(T / dt)
        if not np.isclose(dt * steps, T, atol=1e-12, rtol=1e-12):
            raise ValueError("Final time must be an integer multiple of dt")
        u, c = (np.asarray(field, dtype=float).copy() for field in initial)
        nv = self.Mu.shape[0]
        p = np.zeros(self.B.shape[0])
        if u.shape != (nv,) or c.shape != (self.Mc.shape[0],) or not all(np.all(np.isfinite(v)) for v in (u, c)):
            raise ValueError("Invalid initial velocity or concentration")
        yield 0.0, u.copy(), c.copy(), p.copy()

        rhs_u = np.zeros(nv + p.size - 1)
        lag_u, lag_c = self.loads(u, c)
        for step in range(1, steps + 1):
            if step == 1:
                alpha = 1.0
                u_hist, c_hist = u, c
                explicit_u, explicit_c, forcing_c = lag_u, lag_c, c
            else:
                alpha = 1.5
                cur_u, cur_c = self.loads(u, c)
                u_hist, c_hist = 2.0 * u - 0.5 * u_old, 2.0 * c - 0.5 * c_old
                explicit_u, explicit_c = 2.0 * cur_u - lag_u, 2.0 * cur_c - lag_c
                forcing_c = 2.0 * c - c_old
                lag_u, lag_c = cur_u, cur_c
            momentum, transport = self._linear_solvers(alpha, dt)
            rhs_u[:nv] = self.Mu @ (u_hist / dt) - explicit_u - self.gprime * (self.G @ self.buoyant_concentration(forcing_c))
            rhs_c = self.Mc @ (c_hist / dt) - explicit_c
            vector = momentum.solve(rhs_u)
            u_old, c_old = u, c
            u, c = vector[:nv], transport.solve(rhs_c)
            if not np.all(np.isfinite(vector)) or not np.all(np.isfinite(c)):
                raise FloatingPointError(f"Nonfinite FEM state at step {step}, t={step * dt:g}")
            if step % save_every == 0 or step == steps:
                p[1:] = vector[nv:]
                p[0] = 0.0
                p -= (self.pressure_weights @ p) / self.width
                yield step * dt, u.copy(), c.copy(), p.copy()
