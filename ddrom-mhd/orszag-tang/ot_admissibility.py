"""Optional reduced-coordinate feasibility corrections for the explicit POD step."""
import numpy as np
from scipy.optimize import nnls
from scipy.sparse import csr_matrix


class Admissibility:
    """Restore lower bounds on density and pressure without changing the trial space.

    Each iteration finds a small physical-norm correction for the currently
    violated linearized inequalities. Recheck all cells after each solve.
    This is a feasibility iteration, not a nonlinear constrained optimum.
    """

    def __init__(self, projection, density=0.1, pressure=0.04):
        if not np.isfinite([density, pressure]).all() or min(density, pressure) <= 0:
            raise ValueError("Density and pressure bounds must be positive")
        self.projection = projection
        self.density = density
        self.pressure = pressure
        rom = projection.rom
        self.index = rom.fom.to_fom_state(np.arange(rom.reference.size).reshape(rom.fom.shape)).astype(int)
        self.steps = 0
        self.iterations = 0

    def _inequalities(self, state):
        """Return A, b for A dz >= b, using shared right/top faces at seams."""
        rom = self.projection.rom
        m = rom.fom
        rho, mx, my, energy, bx, by = m.to_fom_state(state)
        low = rho < self.density
        if np.any(low):
            # Restore density first so the pressure derivative is defined.
            return rom.decoder[self.index[0, low]].toarray(), 1.01*self.density - rho[low]

        bx = 0.5*(bx + np.roll(bx, -1, axis=1))
        by = 0.5*(by + np.roll(by, -1, axis=0))
        p = (m.gamma-1)*(energy - 0.5*((mx*mx + my*my)/rho + bx*bx + by*by))
        bad = p < self.pressure
        if not np.any(bad):
            return None
        u, v = mx[bad]/rho[bad], my[bad]/rho[bad]
        j, i = np.nonzero(bad)
        # Derivatives of internal energy with respect to the six local
        # channels followed by the other two faces used in the Bcc average.
        ids = np.vstack((self.index[:, bad], self.index[4, j, (i+1) % m.nx],
                         self.index[5, (j+1) % m.ny, i])).T
        dx, dy = -0.5*bx[bad], -0.5*by[bad]
        grad = np.stack([0.5*(u*u+v*v), -u, -v, np.ones_like(u), dx, dy, dx, dy], axis=1)
        rows = csr_matrix((grad.ravel(), ids.ravel(), np.arange(0, ids.size+1, 8)),
                          shape=(j.size, state.size))
        # A small buffer avoids repeating the same constraint at roundoff.
        return (rows @ rom.decoder).toarray(), (1.025*self.pressure - p[bad])/(m.gamma-1)

    def correct(self, state, z):
        """Iterate in z only. Fail explicitly if the prescribed bounds are unmet."""
        for iteration in range(31):
            constraints = self._inequalities(state)
            if constraints is None:
                self.steps += int(iteration > 0)
                self.iterations += iteration
                return state, z
            if iteration == 30:
                raise RuntimeError("Reduced admissibility correction did not converge")
            a, b = constraints
            # Minimize ||V dz||^2/2 subject to A dz >= b. Solve the small
            # nonnegative dual with a ridge for dependent active gradients.
            c = self.projection.factor.solve(a.T)
            lower = np.linalg.cholesky(a @ c + 1e-10*np.eye(len(b)))
            weights, _ = nnls(lower.T, np.linalg.solve(lower, b), maxiter=10*len(b))
            z = z + c @ weights
            state = self.projection.rom.decode_global(z).reshape(state.shape)
