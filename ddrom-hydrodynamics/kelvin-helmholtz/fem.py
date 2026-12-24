"""Rectangular periodic quadratic-velocity, linear-pressure finite elements."""

import numpy as np
import skfem as fe
from scipy.fft import irfft2, rfft2
from scipy.sparse import bmat, csr_matrix
from scipy.sparse.linalg import splu
from skfem.models.poisson import laplace, mass, unit_load

from convection import convection_evaluator
from modal import _adjoint, _hermitian, _matvec


NU = .0002


def evaluation(basis, lift, axis=None):
    """Sparse evaluation of a periodic field or derivative at quadrature points."""
    phi = [item[0] for item in basis.basis]
    data = np.stack([f if axis is None else f.grad[axis] for f in phi], axis=-1)
    nloc = len(phi)
    cols = np.repeat(lift.indices[basis.element_dofs.T], basis.dx.shape[1], axis=0)
    return csr_matrix((data.ravel(), cols.ravel(), np.arange(0, data.size+1, nloc)),
                      shape=(basis.dx.size, lift.shape[1]))


def periodic_lift(basis, nx, ny, Lx, Ly):
    grid = basis.doflocs * np.array([[nx / Lx], [ny / Ly]])
    i, j = np.rint(grid).astype(int)
    np.testing.assert_allclose(grid, (i, j), atol=1e-10, rtol=0)
    ids = i % nx + nx * (j % ny)
    if np.unique(ids).size != nx * ny:
        raise ValueError("Incomplete rectangular periodic grid")
    return csr_matrix((np.ones(basis.N), (np.arange(basis.N), ids)), shape=(basis.N, nx * ny))


def seam_pairs(basis, Lx, Ly):
    xy = basis.doflocs

    def edge(axis, value):
        ids = np.flatnonzero(xy[axis] == value)
        return ids[np.argsort(xy[1 - axis, ids])]

    return np.hstack([(edge(axis, 0), edge(axis, length)) for axis, length in enumerate((Lx, Ly))])


def _symbol(matrix, rows, nx, ny):
    kernel = matrix[rows, :].toarray().reshape(len(rows), ny, 2, nx, 2)
    kernel = kernel.transpose(0, 2, 4, 1, 3).reshape(len(rows), 4, ny, nx)
    return rfft2(kernel).conj().transpose(2, 3, 0, 1)


def _velocity_symbol(matrix, nx, ny):
    scalar = _symbol(matrix, [0, 1, 2 * nx, 2 * nx + 1], nx, ny)
    symbol = np.zeros((*scalar.shape[:2], 8, 8), dtype=scalar.dtype)
    symbol[..., :4, :4] = symbol[..., 4:, 4:] = scalar
    return symbol


def _pack(velocity, nx, ny):
    return velocity.reshape(2, ny, 2, nx, 2).transpose(0, 2, 4, 1, 3).reshape(8, ny, nx)


def _unpack(packed, nx, ny):
    return packed.reshape(2, 2, 2, ny, nx).transpose(0, 3, 1, 4, 2).reshape(2, -1)


class RectangularFEM:
    """Periodic Taylor–Hood assembly with quadrature and a Fourier-block mass solve."""

    def __init__(self, nx, ny, nu=NU, Lx=2., Ly=1.):
        if (min(nx, ny) < 3 or not np.isfinite([Lx, Ly, nu]).all()
                or min(Lx, Ly) <= 0 or nu < 0):
            raise ValueError("Require at least three intervals, positive finite side lengths and nonnegative viscosity")
        self.nx, self.ny, self.Lx, self.Ly, self.nu = nx, ny, Lx, Ly, nu
        self.mesh = fe.MeshTri.init_tensor(np.linspace(0, Lx, nx + 1), np.linspace(0, Ly, ny + 1))
        V = self.V = fe.Basis(self.mesh, fe.ElementTriP2(), intorder=6)
        Q = self.Q = V.with_element(fe.ElementTriP1())
        P = self.P = periodic_lift(V, 2 * nx, 2 * ny, Lx, Ly)
        R = self.R = periodic_lift(Q, nx, ny, Lx, Ly)
        self.seams = seam_pairs(V, Lx, Ly), seam_pairs(Q, Lx, Ly)
        self.M = (P.T @ fe.asm(mass, V) @ P).tocsr()
        self.K = (P.T @ fe.asm(laplace, V) @ P).tocsr()
        self.pw = R.T @ fe.asm(unit_load, Q)
        self.Bx, self.By = [
            (R.T @ fe.asm(fe.BilinearForm(lambda u, q, w: q * u.grad[i]), V, Q) @ P).tocsr()
            for i in (0, 1)
        ]
        self.E, self.Dx, self.Dy = [evaluation(V, P, i) for i in (None, 0, 1)]
        self.w = V.dx.ravel()

    def factor(self, matrix):
        """Direct Fourier-block saddle solve used for the mass projection."""
        nx, ny = self.nx, self.ny
        blocks = np.zeros((ny, nx // 2 + 1, 9, 9), dtype=np.complex128)
        blocks[..., :8, :8] = _velocity_symbol(matrix, nx, ny)
        blocks[..., 8:9, :8] = np.concatenate(
            [_symbol(B, [0], nx, ny) for B in (self.Bx, self.By)], axis=-1)
        blocks[0, 0, 8, :8] = 0.
        blocks[0, 0, 8, 8] = 1.
        blocks[..., :8, 8] = -blocks[..., 8, :8].conj()
        inverse = np.ascontiguousarray(np.linalg.inv(blocks)[..., :8].transpose(2, 3, 0, 1))
        area = self.pw.sum()

        def solve(rhs):
            load = rfft2(_pack(rhs, nx, ny))
            fields = irfft2(np.einsum("ijyx,jyx->iyx", inverse, load), s=(ny, nx))
            if not np.isfinite(fields).all():
                raise FloatingPointError("Nonfinite rectangular saddle solution")
            pressure = fields[8].ravel()
            pressure -= (self.pw @ pressure) / area
            return _unpack(fields[:8], nx, ny), pressure

        return solve

    def sparse_factor(self, A):
        """Factor the assembled saddle operator directly for verification."""
        # Drop the constant-pressure null direction by pinning p[0]. The
        # omitted divergence equation follows from periodicity. Recenter p.
        X, Y = self.Bx[1:], self.By[1:]
        lu = splu(bmat([[A, None, -X.T], [None, A, -Y.T], [X, Y, None]], format="csc"))
        size = 2*A.shape[0]
        def solve(rhs):
            z = lu.solve(np.concatenate((rhs.ravel(), np.zeros(X.shape[0]))))
            if not np.isfinite(z).all():
                raise FloatingPointError("Nonfinite solution. Check dt and mesh resolution.")
            p = np.r_[0., z[size:]]
            p -= (self.pw @ p) / self.pw.sum()
            return z[:size].reshape(2, -1), p
        return solve

    def project(self, u_function, v_function):
        """Constrained L2 projection of two analytic velocity components."""
        x, y = self.V.global_coordinates()
        rhs = np.stack([self.E.T @ (self.V.dx * f(x, y)).ravel()
                        for f in (u_function, v_function)])
        return self.factor(self.M)(rhs)[0]

    def convection(self, velocity):
        # For continuous periodic FE functions, integration by parts gives
        # skew transport (U.grad)U + 1/2 div(U) U. Its work is zero.
        u, v = velocity
        a, b = self.E @ u, self.E @ v
        ux, vy = self.Dx @ u, self.Dy @ v
        half_div = .5*(ux+vy)
        return np.stack((self.E.T @ (self.w*(a*(ux+half_div)+b*(self.Dy @ u))),
                         self.E.T @ (self.w*(b*(vy+half_div)+a*(self.Dx @ v)))))

    def evolve(self, initial, dt, steps):
        """Yield (velocity, pressure) from time zero through steps*dt.

        Startup is backward Euler with explicit convection. Thereafter use
        BDF2 with extrapolated loads 2N_k-N_{k-1}. The multiplier is dt*p.
        """
        if not np.isfinite(dt) or dt <= 0 or steps < 0:
            raise ValueError("Require finite dt > 0 and nonnegative steps")
        U = initial
        N = self.convection(U)
        # Pressure at t=0 from differentiated constraint B U' = 0.
        _, p = self.sparse_factor(self.M)(-N-self.nu*(self.K @ U.T).T)
        yield U, p
        for k in range(steps):
            if k == 0:
                solve = self.sparse_factor(self.M + dt*self.nu*self.K)
                rhs = (self.M @ U.T).T - dt*N
            else:
                if k == 1:
                    del solve
                    solve = self.sparse_factor(1.5*self.M + dt*self.nu*self.K)
                rhs = (self.M @ (2*U-.5*old_U).T).T - dt*(2*N-old_N)
            old_U, old_N = U, N
            U, multiplier = solve(rhs)
            yield U, multiplier/dt
            if k+1 < steps:
                N = self.convection(U)

    def diagnostics(self, velocity, pressure):
        u, v = velocity
        a, b = self.E @ u, self.E @ v
        div = (self.Dx @ u) + (self.Dy @ v)
        curl = (self.Dx @ v) - (self.Dy @ u)
        def jump(lift, field, pair):
            left, right = pair
            values = lift @ field
            return np.max(np.abs(values[left]-values[right]))
        return dict(transverse_rms=np.sqrt(self.w @ (b*b)),
                    kinetic_energy=.5*(self.w @ (a*a+b*b)),
                    enstrophy=.5*(self.w @ (curl*curl)),
                    mean_u=self.w @ a, mean_v=self.w @ b,
                    divergence_l2=np.sqrt(self.w @ (div*div)),
                    weak_divergence_linf=np.max(np.abs(self.Bx @ u+self.By @ v)),
                    pressure_mean=self.pw @ pressure,
                    periodic_jump=max(jump(self.P, u, self.seams[0]),
                                      jump(self.P, v, self.seams[0]),
                                      jump(self.R, pressure, self.seams[1])))


class RectangularModes:
    """Exact pressure-nullspace modal factorization of assembled rectangular FE operators."""

    def __init__(self, fem, dt):
        nx, ny = self.nx, self.ny = fem.nx, fem.ny
        mass_symbol, stiffness = (_hermitian(_velocity_symbol(matrix, nx, ny)) for matrix in (fem.M, fem.K))
        divergence = np.concatenate([_symbol(B, [0], nx, ny) for B in (fem.Bx, fem.By)], axis=-1)
        divergence[0, 0] = 0.

        # Mass whitening precedes nullspace and stiffness diagonalization.
        unwhiten = np.linalg.solve(_adjoint(np.linalg.cholesky(mass_symbol)),
                                  np.broadcast_to(np.eye(8), mass_symbol.shape))
        orthogonal, _ = np.linalg.qr(_adjoint(divergence @ unwhiten), mode="complete")
        null = unwhiten @ orthogonal[..., :, 1:]
        eig, rotations = np.linalg.eigh(_hermitian(_adjoint(null) @ stiffness @ null))
        zero_eig, zero_rotation = np.linalg.eigh(
            _hermitian(_adjoint(unwhiten[0, 0]) @ stiffness[0, 0] @ unwhiten[0, 0]))
        self.basis = np.zeros_like(mass_symbol)
        self.basis[..., :, :7] = null @ rotations
        self.basis[0, 0] = unwhiten[0, 0] @ zero_rotation
        lam = np.pad(eig, ((0, 0), (0, 0), (0, 1)))
        lam[0, 0] = zero_eig
        self.projection = _adjoint(self.basis)
        self.mass_projection = self.projection @ mass_symbol
        self.start_inverse = 1. / (1. + dt * fem.nu * lam)
        self.step_inverse = 1. / (1.5 + dt * fem.nu * lam)
        self.viscous_decay = fem.nu * lam

        denominator = np.sum(np.abs(divergence) ** 2, axis=-1, keepdims=True)
        denominator[0, 0] = 1.
        self.pressure_projection = divergence / denominator
        self.pressure_mass = self.pressure_projection @ mass_symbol @ self.basis
        self.pressure_stiffness = fem.nu * (self.pressure_projection @ stiffness @ self.basis)
        expected = np.broadcast_to(np.diag([1.] * 7 + [0.]), mass_symbol.shape).copy()
        expected[0, 0] = np.eye(8)
        self.identities = {
            "max_abs_divergence_symbol": float(np.max(np.abs(divergence @ self.basis))),
            "max_abs_mass_orthonormality_error": float(np.max(np.abs(self.mass_projection @ self.basis - expected))),
            "max_scaled_stiffness_diagonalization_error": float(
                np.max(np.abs(self.projection @ stiffness @ self.basis - lam[..., :, None] * np.eye(8)))
                / np.max(np.abs(lam))),
        }
        if max(self.identities.values()) > 2e-11:
            raise ArithmeticError(f"Unexpected rectangular FEM modal residuals: {self.identities}")

    def fft(self, velocity):
        return rfft2(_pack(velocity, self.nx, self.ny)).transpose(1, 2, 0)

    def decode(self, coefficients):
        packed = irfft2(_matvec(self.basis, coefficients).transpose(2, 0, 1), s=(self.ny, self.nx))
        return _unpack(packed, self.nx, self.ny)

    def pressure(self, state, rate, forcing):
        wave = (_matvec(self.pressure_mass, rate) + _matvec(self.pressure_stiffness, state)
                + _matvec(self.pressure_projection, forcing))
        return irfft2(wave[..., 0], s=(self.ny, self.nx)).ravel()


def remove_mean(fem, pressure):
    return pressure - (fem.pw @ pressure) / fem.pw.sum()


class RectangularModalFEM(RectangularFEM):
    """Full Taylor–Hood FEM with exact convection and diagonal Fourier time stepping."""

    def __init__(self, nx, ny, dt, nu=NU, Lx=2., Ly=1.):
        super().__init__(nx, ny, nu, Lx, Ly)
        self.convection = self.convection_load = convection_evaluator(self)
        self.modes = RectangularModes(self, dt)
        self.dt = dt
        self.convection_evaluations = 0

    def modal_force(self, velocity):
        wave = self.modes.fft(self.convection(velocity))
        self.convection_evaluations += 1
        return wave, _matvec(self.modes.projection, wave)

    def saved_states(self, initial, steps, stride):
        """Yield saved velocity and pressure while evaluating convection every step."""
        modes, dt = self.modes, self.dt
        current = _matvec(modes.mass_projection, modes.fft(initial))
        wave, load = self.modal_force(initial)
        initial_rate = -load - modes.viscous_decay * current
        yield 0, initial, remove_mean(self, modes.pressure(current, initial_rate, wave))

        for step in range(1, steps + 1):
            if step == 1:
                alpha, history, explicit = 1., current, load
                inverse = modes.start_inverse
            else:
                alpha, history, explicit = 1.5, 2.*current - .5*previous, 2.*load - old_load
                inverse = modes.step_inverse
            new = inverse * (history - dt*explicit)
            velocity = modes.decode(new)
            if step % stride == 0 or step == steps:
                rate = (alpha*new - history) / dt
                forcing = wave if step == 1 else 2.*wave - old_wave
                pressure = remove_mean(self, modes.pressure(new, rate, forcing))
                yield step, velocity, pressure
            previous, current = current, new
            old_wave, old_load = wave, load
            if step < steps:
                wave, load = self.modal_force(velocity)


def seam_indices(lift, pairs):
    if not (np.all(np.diff(lift.indptr) == 1) and np.all(lift.data == 1.)):
        raise ValueError("Expected a nodal gather for the periodic lift")
    return lift.indices[pairs]


class FastDiagnostics:
    """Compute the same norms, moments, and seam checks as RectangularFEM.diagnostics."""

    def __init__(self, fem):
        self.fem = fem
        self.velocity_seams = seam_indices(fem.P, fem.seams[0])
        self.pressure_seams = seam_indices(fem.R, fem.seams[1])
        self.mean = fem.E.T @ fem.w
        # Each derivative of a P2 field is linear on its triangle, so degree
        # two integrates its quadratic norm exactly with three points.
        basis = fe.Basis(fem.mesh, fem.V.elem, intorder=2)
        np.testing.assert_array_equal(basis.doflocs, fem.V.doflocs)
        self.dx = evaluation(basis, fem.P, 0)
        self.dy = evaluation(basis, fem.P, 1)
        self.weights = basis.dx.ravel()

    def __call__(self, velocity, pressure):
        fem = self.fem
        u, v = velocity
        mass_u, mass_v = u @ (fem.M @ u), v @ (fem.M @ v)
        div = self.dx @ u + self.dy @ v
        curl = self.dx @ v - self.dy @ u

        left, right = self.velocity_seams
        pleft, pright = self.pressure_seams
        return dict(transverse_rms=np.sqrt(mass_v), kinetic_energy=.5 * (mass_u + mass_v),
                    enstrophy=.5 * (self.weights @ (curl * curl)), mean_u=self.mean @ u, mean_v=self.mean @ v,
                    divergence_l2=np.sqrt(self.weights @ (div * div)),
                    weak_divergence_linf=np.max(np.abs(fem.Bx @ u + fem.By @ v)),
                    pressure_mean=fem.pw @ pressure,
                    periodic_jump=max(np.max(np.abs(u[left] - u[right])),
                                      np.max(np.abs(v[left] - v[right])),
                                      np.max(np.abs(pressure[pleft] - pressure[pright]))))
