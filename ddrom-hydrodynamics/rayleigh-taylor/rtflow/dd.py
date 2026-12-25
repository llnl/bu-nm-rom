"""Conforming DD-FEM for the miscible Boussinesq Rayleigh–Taylor experiment."""

from pathlib import Path
from time import perf_counter
import operator

import numpy as np
from scipy import linalg as la, sparse as sp
from scipy.sparse.linalg import splu
import skfem as fe
from skfem.models.poisson import laplace, mass


def _node_ids(intervals):
    y, x = np.indices((intervals + 1, intervals + 1))
    return x.ravel(), y.ravel()


def _interior_and_boundary(intervals):
    x, y = _node_ids(intervals)
    interior = (x > 0) & (y > 0) & (x < intervals) & (y < intervals)
    return np.flatnonzero(interior), np.flatnonzero(~interior)


def _ordered(basis, resolution):
    x, y = np.rint(resolution * basis.doflocs).astype(int)
    ids = y * (1 + x.max()) + x
    if not np.array_equal(np.sort(ids), np.arange(len(ids))):
        raise ValueError("Local basis requires a tensor ordering of nodal coordinates")
    return np.argsort(ids)


class LocalTile:
    """Square P2/P1/P1 tile with a divergence-constrained harmonic lift."""

    def __init__(self, m, cells_per_unit, scalar_weight=1.):
        if m < 2 or cells_per_unit < m or not np.isfinite(scalar_weight) or scalar_weight <= 0:
            raise ValueError("Expected at least two cells per tile and a positive scalar metric")
        self.m, self.cells_per_unit, self.scalar_weight = m, cells_per_unit, scalar_weight
        axis = np.linspace(0., m / cells_per_unit, m + 1)
        mesh = fe.MeshTri.init_tensor(axis, axis)
        velocity = fe.Basis(mesh, fe.ElementTriP2(), intorder=6)
        linear = velocity.with_element(fe.ElementTriP1())
        vu, cp = _ordered(velocity, 2 * cells_per_unit), _ordered(linear, cells_per_unit)
        self.n_v, self.n_c = len(vu), len(cp)
        mass_u = fe.asm(mass, velocity)[vu][:, vu]
        mass_c = fe.asm(mass, linear)[cp][:, cp]
        diffusion_u = fe.asm(laplace, velocity)[vu][:, vu]
        diffusion_c = fe.asm(laplace, linear)[cp][:, cp]
        self.M = sp.block_diag((mass_u, mass_u, scalar_weight * mass_c), format="csr")
        self.K = sp.block_diag((diffusion_u, diffusion_u, scalar_weight * diffusion_c), format="csr")
        divergence = [fe.asm(fe.BilinearForm(lambda u, q, w: q*u.grad[d]), velocity, linear)[cp][:, vu]
                      for d in (0, 1)]
        self.B = sp.hstack((*divergence, sp.csr_matrix((self.n_c, self.n_c))), format="csr")
        ui, ub = _interior_and_boundary(2 * m)
        self.pi, self.pb = _interior_and_boundary(m)
        self.i = np.r_[ui, self.n_v + ui, 2 * self.n_v + self.pi]
        self.b = np.r_[ub, self.n_v + ub, 2 * self.n_v + self.pb]
        self.Mii, self.Kii = self.M[self.i][:, self.i], self.K[self.i][:, self.i]
        self.Bii = self.B[self.pi][:, self.i]
        constraint = cells_per_unit * self.Bii
        saddle = sp.bmat([[self.Kii, constraint.T], [constraint, None]], format="csc")
        rhs = sp.vstack((self.K[self.i][:, self.b], cells_per_unit * self.B[self.pi][:, self.b]))
        self.lift = splu(saddle).solve(-rhs.toarray())[:len(self.i)]
        self._constraint = constraint
        self._normal = la.cho_factor((constraint @ constraint.T).toarray())
        if np.max(np.abs(constraint @ self.lift + rhs[len(self.i):].toarray())) > 1e-10:
            raise ArithmeticError("The tile lift fails the interior pressure moments")

    def kernel(self, columns):
        """Orthogonally project columns onto the zero-trace divergence kernel."""
        return columns - self._constraint.T @ la.cho_solve(self._normal, self._constraint @ columns)

    def residual(self, full_rows):
        """Remove the trace lift from full tile increments and return admissible interior rows."""
        full_rows = np.asarray(full_rows)
        if full_rows.shape[-1] != self.M.shape[0]:
            raise ValueError("Unexpected packed tile dimension")
        flat = full_rows.reshape(-1, full_rows.shape[-1])
        interior = flat[:, self.i] - flat[:, self.b] @ self.lift.T
        return self.kernel(interior.T).T.reshape(*full_rows.shape[:-1], len(self.i))

    def test_map(self, basis):
        """Local map from latent and boundary coordinates to the full joint field."""
        test = np.zeros((self.M.shape[0], basis.shape[1] + len(self.b)))
        test[self.i] = np.column_stack((basis, self.lift))
        test[self.b, basis.shape[1]:] = np.eye(len(self.b))
        return test

    def complete_basis(self):
        """Mass-orthonormal basis spanning the full admissible tile interior."""
        kernel = la.null_space(self.Bii.toarray())
        gram = kernel.T @ (self.Mii @ kernel)
        return la.solve_triangular(la.cholesky(gram, lower=True), kernel.T, lower=True).T

    def gather_maps(self, fem, origins):
        """Number local joint velocity/scalar and pressure nodes on the actual global mesh."""
        nx, ny = fem.n * fem.width, fem.n
        origins = np.asarray(origins)
        if (fem.n != self.cells_per_unit or origins.ndim != 2 or origins.shape[1] != 2
                or not np.issubdtype(origins.dtype, np.integer) or np.any(origins[:, 1] < 0)
                or np.any(origins[:, 1] > ny - self.m)):
            raise ValueError("Tile origins must be integer cells on the reference mesh")
        x, y = _node_ids(2 * self.m)
        x = (2 * origins[:, 0, None] + x) % (2 * nx)
        y = 2 * origins[:, 1, None] + y
        vel = x + (y - 1) * (2 * nx)
        at_wall = (y == 0) | (y == 2 * ny)
        n_scalar_velocity = fem.Mu.shape[0] // 2
        if n_scalar_velocity != (2 * ny - 1) * (2 * nx):
            raise ValueError("Unexpected count of free P2 velocity nodes")
        x, y = _node_ids(self.m)
        x = (origins[:, 0, None] + x) % nx
        y = origins[:, 1, None] + y
        pressure = x + y * nx
        fields = np.concatenate((np.where(at_wall, -1, vel),
                                 np.where(at_wall, -1, n_scalar_velocity + vel),
                                 2 * n_scalar_velocity + pressure), axis=1)
        return fields, pressure

    def extract(self, fem, u, c, origins):
        """Collect tile fields from arbitrary leading batches of FEM coordinates."""
        fields, _ = self.gather_maps(fem, origins)
        packed = np.concatenate((u, c, np.zeros((*u.shape[:-1], 1))), axis=-1)
        return packed[..., fields]


class Decoder:
    """Trace-free rational correction applied to the learned interior coordinates."""

    def __init__(self, correction, W_in, b_in, W_out):
        self.correction = np.asarray(correction, dtype=float)
        self.W_in, self.b_in, self.W_out = [np.asarray(a, dtype=float) for a in (W_in, b_in, W_out)]
        if (self.correction.ndim != 2 or self.W_in.ndim != 2 or
                self.b_in.shape != (self.W_in.shape[1],)
                or self.W_out.shape != (self.W_in.shape[1], self.correction.shape[1])
                or not all(np.isfinite(a).all() for a in
                           (self.correction, self.W_in, self.b_in, self.W_out))):
            raise ValueError("Invalid rational decoder arrays")
        self.zero = self.activation(self.b_in)

    @staticmethod
    def activation(x):
        return .5 * (x + x / (1. + x*x))

    @classmethod
    def from_npz(cls, path):
        with np.load(Path(path), allow_pickle=False) as archive:
            return cls(*(archive[name] for name in ("correction", "W_in", "b_in", "W_out")))

    def coefficients(self, q):
        x = q[..., :self.W_in.shape[0]] @ self.W_in + self.b_in
        return (self.activation(x) - self.zero) @ self.W_out


def _assemble(local, indices, size):
    """Assemble a repeated local matrix with one sentinel for fixed DOFs."""
    rows = np.broadcast_to(indices[:, :, None], (len(indices), *local.shape))
    cols = np.broadcast_to(indices[:, None, :], rows.shape)
    valid = (rows < size) & (cols < size) & (local != 0.)
    values = np.broadcast_to(local, rows.shape)[valid]
    return sp.coo_matrix((values, (rows[valid], cols[valid])), shape=(size, size)).tocsc()


class CondensedStep:
    """Eliminate local latent unknowns before the coupled trace solve."""

    def __init__(self, model, alpha_over_dt):
        self.model = model
        r = model.rank
        a = alpha_over_dt * model._mass + model._diffusion
        bt = -model._divergence.T
        self.interior = la.cho_factor(a[:r, :r])
        self.coupling = np.column_stack((a[:r, r:], bt[:r]))
        self.backsolve = la.cho_solve(self.interior, self.coupling)
        external = np.block([[a[r:, r:], bt[r:]], [bt[r:].T, np.zeros((bt.shape[1], bt.shape[1]))]])
        schur = external - self.coupling.T @ self.backsolve
        factor_trace = splu if model._trace_factor is None else model._trace_factor
        self.factor = factor_trace(_assemble(schur, model._external, model.n_external))

    def solve(self, rhs):
        model = self.model
        latent = la.cho_solve(self.interior, rhs[:model.n_latent].reshape(-1, model.rank).T).T
        correction = model._scatter(self.coupling, latent, model._external, model.n_external)
        right = -correction
        right[:model.n_trace] += rhs[model.n_latent:]
        external = self.factor.solve(right)
        local = np.r_[external, 0.][model._external]
        latent -= local @ self.backsolve.T
        return np.r_[latent.ravel(), external[:model.n_trace]], np.r_[0., external[model.n_trace:]]


class DDModel:
    """Shared-trace online DD-FEM on a tiled periodic-x rectangle with walls."""

    def __init__(self, fem, tile, basis, decoder=None, *, trace_factor=None):
        begin = perf_counter()
        if fem.n % tile.m or fem.n != tile.cells_per_unit:
            raise ValueError("The local tile size must divide the full mesh")
        self.fem, self.tile, self.decoder = fem, tile, decoder
        self._trace_factor = trace_factor
        basis = np.asarray(basis, dtype=float)
        if (basis.ndim != 2 or basis.shape[0] != len(tile.i) or basis.shape[1] < 1
                or not np.isfinite(basis).all() or np.max(np.abs(tile.Bii @ basis)) > 1e-10):
            raise ValueError("Local modes must lie in the trace-free divergence kernel")
        self.rank = rank = basis.shape[1]
        self.n_u, self.n_c = fem.Mu.shape[0], fem.Mc.shape[0]
        x, y = np.meshgrid(np.arange(0, fem.n * fem.width, tile.m), np.arange(0, fem.n, tile.m))
        self.origins = np.column_stack((x.ravel(), y.ravel()))
        fields, pressures = tile.gather_maps(fem, self.origins)
        self._interior_dofs = fields[:, tile.i]
        self._trace_dofs = np.unique(fields[:, tile.b])
        self._trace_dofs = self._trace_dofs[self._trace_dofs >= 0]
        self.p_nodes = np.unique(pressures[:, tile.pb])
        np.testing.assert_array_equal(np.sort(np.r_[self._interior_dofs.ravel(), self._trace_dofs]),
                                      np.arange(self.n_u + self.n_c))
        self.n_latent = len(fields) * rank
        self.n_trace = len(self._trace_dofs)
        self.n_state = self.n_latent + self.n_trace
        self.n_external = self.n_trace + len(self.p_nodes) - 1
        trace_ids = np.searchsorted(self._trace_dofs, fields[:, tile.b])
        pressure_ids = np.searchsorted(self.p_nodes, pressures[:, tile.pb])
        self._local_state = np.column_stack((np.arange(self.n_latent).reshape(-1, rank),
                                            np.where(fields[:, tile.b] >= 0,
                                                     self.n_latent + trace_ids, self.n_state)))
        self._external = np.column_stack((np.where(fields[:, tile.b] >= 0, trace_ids, self.n_external),
                                         np.where(pressure_ids > 0, self.n_trace + pressure_ids - 1,
                                                  self.n_external)))
        test = tile.test_map(basis)
        self._inner_reconstruction = test[tile.i]
        mixed_diffusion = np.r_[np.full(2 * tile.n_v, fem.nu), np.full(tile.n_c, fem.kappa)]
        self._mass = test.T @ (tile.M @ test)
        self._diffusion = test.T @ (mixed_diffusion[:, None] * (tile.K @ test))
        self._divergence = tile.B[tile.pb] @ test
        if decoder is not None:
            self._audit_decoder(test, mixed_diffusion)
            self._trial_reconstruction = np.column_stack((self._inner_reconstruction, decoder.correction))
        else:
            self._trial_reconstruction = self._inner_reconstruction
        self.assembly_seconds = perf_counter() - begin

    def _audit_decoder(self, test, mixed_diffusion):
        tile, model = self.tile, self.decoder
        correction = model.correction
        if correction.shape[0] != len(tile.i) or model.W_in.shape[0] > self.rank:
            raise ValueError("Correction and encoder do not match the selected tile basis")
        # The mass and diffusion terms stay exact in the fixed test space.
        mass_coupling = test.T @ (tile.M[:, tile.i] @ correction)
        diff_coupling = test.T @ (mixed_diffusion[:, None] * (tile.K[:, tile.i] @ correction))
        # The online pressure equation uses the fixed linear map. A correction
        # must also annihilate pressure moments on the shared tile trace.
        pressure_coupling = tile.B[:, tile.i] @ correction
        if np.max(np.abs(pressure_coupling)) > 1e-10:
            raise ValueError("Decoder correction violates the full tile pressure moments")
        if max(np.max(np.abs(mass_coupling)), np.max(np.abs(diff_coupling))) > 1e-10:
            raise ValueError("Decoder correction does not preserve the constrained test equations")

    @staticmethod
    def _scatter(matrix, rows, indices, size):
        """Apply a repeated local transpose action and sum shared coordinates."""
        return np.bincount(indices.ravel(), weights=(rows @ matrix).ravel(), minlength=size+1)[:size]

    def decode(self, state):
        local = np.r_[state, 0.][self._local_state]
        trial = local if self.decoder is None else np.column_stack((local, self.decoder.coefficients(local)))
        full = np.empty(self.n_u + self.n_c)
        full[self._interior_dofs] = trial @ self._trial_reconstruction.T
        full[self._trace_dofs] = state[self.n_latent:]
        return full[:self.n_u], full[self.n_u:]

    def project(self, u, c):
        """Apply the fixed joint test transpose to exact assembled FEM loads."""
        packed = np.r_[u, self.tile.scalar_weight * c]
        reduced = self._scatter(self._inner_reconstruction, packed[self._interior_dofs],
                                self._local_state, self.n_state)
        reduced[self.n_latent:] += packed[self._trace_dofs]
        return reduced

    def mass_action(self, state):
        local = np.r_[state, 0.][self._local_state]
        return self._scatter(self._mass, local, self._local_state, self.n_state)

    def _load(self, u, c):
        fem = self.fem
        lu, lc = fem.loads(u, c)
        return self.project(lu + fem.gprime * (fem.G @ fem.buoyant_concentration(c)), lc)

    def march(self, dt, T, save_every, initial):
        """Yield sampled online fields and gauge-fixed pressure on the shared nodes."""
        dt, T = float(dt), float(T)
        save_every = operator.index(save_every)
        if dt <= 0 or T <= 0 or save_every < 1 or not np.isfinite(dt+T):
            raise ValueError("Positive finite timestep, horizon and sampling interval are required")
        steps = round(T / dt)
        if steps < 1 or not np.isclose(T, steps * dt, rtol=1e-12, atol=1e-14):
            raise ValueError("The horizon must be a positive integer number of steps")
        u0, c0 = [np.asarray(field, dtype=float) for field in initial]
        if (u0.shape != (self.n_u,) or c0.shape != (self.n_c,)
                or not np.isfinite(u0).all() or not np.isfinite(c0).all()):
            raise ValueError("Initial fields do not match the global assembled mesh")
        fem = self.fem
        begin = perf_counter()
        first = CondensedStep(self, 1. / dt)
        multistep = CondensedStep(self, 1.5 / dt) if steps > 1 else None
        initial_diffusion = self.project(fem.nu * (fem.Ku @ u0), fem.kappa * (fem.Kc @ c0))
        self.setup_seconds = self.assembly_seconds + perf_counter() - begin
        begin = perf_counter()
        yield 0., u0, c0, np.zeros(len(self.p_nodes))
        initial_load = self._load(u0, c0)
        state, pressure = first.solve(-initial_diffusion - initial_load)
        previous_state = np.zeros_like(state)
        previous_load = initial_load
        weights = fem.pressure_weights[self.p_nodes]
        for step in range(1, steps + 1):
            u, c = self.decode(state)
            u, c = u + u0, c + c0
            if not np.isfinite(u).all() or not np.isfinite(c).all():
                raise FloatingPointError(f"Nonfinite reduced state at step {step}")
            if step % save_every == 0 or step == steps:
                pressure = pressure - weights @ pressure / weights.sum()
                yield step * dt, u, c, pressure
            if step < steps:
                load = self._load(u, c)
                history = self.mass_action(2. * state - .5 * previous_state) / dt
                previous_state = state
                state, pressure = multistep.solve(history - initial_diffusion - 2. * load + previous_load)
                previous_load = load
        self.online_seconds = perf_counter() - begin

    def evolve(self, u0, c0, dt, steps, save_every):
        """Collect a sampled trajectory with explicit pressure indexing and timing."""
        times, u, c, p = zip(*self.march(dt, steps * dt, save_every, (u0, c0)))
        return dict(times=np.asarray(times), u=np.stack(u), c=np.stack(c), p=np.stack(p),
                    p_nodes=self.p_nodes.copy(), online_seconds=self.online_seconds,
                    setup_seconds=self.setup_seconds)
