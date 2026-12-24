"""Conforming periodic P2/P1 DD-FEM with shared nodal traces.

A local divergence-constrained harmonic extension plus zero-trace modes
annihilates every interior P1 divergence moment. Remaining trace moments
are assembled over adjacent tiles and imposed via trace multipliers.
The pressure is reported only on the P1 skeleton, with mean there zero.
The local interior pressures have been eliminated, not set to zero.
"""
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import skfem as fe
from scipy.sparse.linalg import splu
from skfem.models.poisson import laplace, mass


def _grid_order(space, scale):
    xy = space.doflocs * scale
    x, y = np.rint(xy).astype(int)
    ids = x + (x.max()+1)*y
    if not np.allclose(xy, [x, y]) or not np.array_equal(np.sort(ids), np.arange(space.N)):
        raise ValueError("Expected tensor-grid FE nodes")
    return np.argsort(ids)


def _edges(d):
    y, x = np.indices((d+1, d+1)).reshape(2, -1)
    mask = (x == 0) | (y == 0) | (x == d) | (y == d)
    return np.flatnonzero(~mask), np.flatnonzero(mask)


class LocalTile:
    """One square with m by m intervals at spacing 1/n, x-fast, u then v."""

    def __init__(self, m=16, n=128):
        if m < 2 or n < m or n % m:
            raise ValueError("Tile size must divide the global intervals and be >= 2")
        self.n, self.m, self.nt = n, m, n//m
        grid = np.arange(m+1)/n
        V = fe.Basis(fe.MeshTri.init_tensor(grid, grid), fe.ElementTriP2(), intorder=6)
        Q = V.with_element(fe.ElementTriP1())
        v, p = _grid_order(V, 2*n), _grid_order(Q, n)
        def vector(form):
            scalar = fe.asm(form, V)[v][:, v]
            return sp.block_diag([scalar, scalar], format="csr")
        self.M, self.K = vector(mass), vector(laplace)
        self.B = sp.hstack([
            fe.asm(fe.BilinearForm(lambda u, q, w: q*u.grad[i]), V, Q)[p][:, v]
            for i in (0, 1)], format="csr")
        self.interior, self.boundary = [np.r_[a, a+V.N] for a in _edges(2*m)]
        self.pi, self.pb = _edges(m)
        I, b = self.interior, self.boundary
        self.Mii = self.M[I][:, I]
        self.Bii = self.B[self.pi][:, I]
        # Minimize the H1 seminorm at fixed trace under interior moments.
        # Scaling divergence by n keeps the local saddle system balanced.
        C = n*self.Bii
        saddle = sp.bmat([[self.K[I][:, I], C.T], [C, None]], format="csc")
        rhs = sp.vstack([self.K[I][:, b], n*self.B[self.pi][:, b]])
        self.lift = splu(saddle).solve(-rhs.toarray())[:len(I)].copy()
        if np.max(np.abs(C @ self.lift + n*self.B[self.pi][:, b].toarray())) > 1.e-10:
            raise ArithmeticError("Interior divergence lift failed")
        self._normal = la.cho_factor((C @ C.T).toarray())
        self._C = C
        self._nodes = self.node_map(self.nt, self.nt)

    def node_map(self, ny, nx):
        """Indices for ny by nx tiles in a periodic donor or global field."""
        d = 2*self.m
        y, x = np.indices((d+1, d+1)).reshape(2, -1)
        ty, tx = np.indices((ny, nx))[..., None]
        ids = (x+tx*d) % (nx*d) + nx*d*((y+ty*d) % (ny*d))
        return np.concatenate([ids, ids+ny*nx*d*d], axis=-1)

    def gather(self, U):
        return np.asarray(U).ravel()[self._nodes]

    def kernel(self, a):
        """Euclidean projection of column vectors into ker(Bii)."""
        return a - self._C.T @ la.cho_solve(self._normal, self._C @ a)

    def residual(self, U):
        """Strip the constrained harmonic lift from local full velocity rows."""
        U = np.asarray(U)
        a = U.reshape(-1, self.M.shape[0])
        r = a[:, self.interior] - a[:, self.boundary] @ self.lift.T
        return self.kernel(r.T).T.reshape(*U.shape[:-1], len(self.interior))

    def nullspace(self):
        """Complete zero-trace interior space for small exactness tests."""
        return la.null_space(self._C.toarray())


def _owners(d, rows):
    """Each tile owns its bottom and left edges, excluding far endpoints."""
    c, j = np.divmod(rows, (d+1)**2)
    y, x = np.divmod(j, d+1)
    owner = c*(2*d-1) + np.where(y % d == 0, x % d, d-1+y % d)
    return np.stack([y//d, x//d, owner])


def _fourier_map(owners, width, phase):
    dy, dx, ids = owners
    z = np.exp(1j*(dy*phase[0]+dx*phase[1]))
    return sp.csr_matrix((z, (np.arange(len(ids)), ids)), shape=(len(ids), width))


def trace_indices(tile_shape, owners, width):
    """Number shared trace owners periodically in the (y, x, coordinate) layout."""
    ny, nx = tile_shape
    dy, dx, ids = owners
    ty, tx = np.indices(tile_shape)[..., None]
    return (((ty + dy) % ny) * nx + (tx + dx) % nx) * width + ids


class RectangularDDModel:
    """Assemble local reduced coefficients and shared traces on a periodic rectangle."""

    def __init__(self, tile, modes, nx, ny):
        if min(nx, ny) < tile.m or nx % tile.m or ny % tile.m:
            raise ValueError("Both rectangular mesh counts must be divisible by the tile size")
        self.tile = tile
        m = tile.m
        modes = np.asarray(modes, dtype=float)
        if modes.ndim != 2 or modes.shape[0] != len(tile.interior):
            raise ValueError("Expected zero-trace interior modes in columns")
        if not np.isfinite(modes).all() or np.max(np.abs(tile.Bii @ modes), initial=0) > 1e-10:
            raise ValueError("Modes must be finite and preserve interior divergence moments")
        self.r = r = modes.shape[1]
        self._v = np.concatenate(
            [np.stack([np.zeros(r, int), np.zeros(r, int), np.arange(r)]),
             _owners(2*m, tile.boundary) + np.array([[0], [0], [r]])], axis=1)
        self._p = _owners(m, tile.pb)
        self.nx, self.ny = nx, ny
        tile_shape = (ny // tile.m, nx // tile.m)
        tile_count = int(np.prod(tile_shape))
        self.shape = (*tile_shape, r + 8*m - 2)
        self.pshape = (*tile_shape, 2*m - 1)
        self._vi = trace_indices(tile_shape, self._v, self.shape[-1]).reshape(tile_count, -1)
        self._pi = trace_indices(tile_shape, self._p, self.pshape[-1]).reshape(tile_count, -1)
        self.nodes = tile.node_map(*tile_shape)
        self._ii = self.nodes[..., tile.interior].reshape(tile_count, -1).copy()
        owned = np.flatnonzero((self._v[0, self.r:] == 0) & (self._v[1, self.r:] == 0))
        owned = owned[np.argsort(self._v[2, self.r + owned])]
        self._bb = self.nodes[..., tile.boundary[owned]].copy()
        self._T = np.column_stack([modes, tile.lift])
        T = np.zeros((tile.M.shape[0], self._T.shape[1]))
        T[tile.interior] = self._T
        T[tile.boundary, r:] = np.eye(len(tile.boundary))
        self.M = T.T @ (tile.M @ T)
        self.K = T.T @ (tile.K @ T)
        self.B = tile.B[tile.pb] @ T

    def _scatter(self, values):
        return np.bincount(self._vi.ravel(), values.ravel()).reshape(self.shape)

    def decode(self, q):
        velocity = np.empty((2, 4 * self.nx * self.ny))
        flat = velocity.ravel()
        flat[self._ii] = q.ravel()[self._vi] @ self._T.T
        flat[self._bb] = q[..., self.r:]
        return velocity

    def project(self, U):
        """Exact Euclidean transpose of decode on already assembled loads."""
        u = U.ravel()
        q = self._scatter(u[self._ii] @ self._T)
        q[..., self.r:] += u[self._bb]
        return q

    def mass(self, q):
        return self._scatter(q.ravel()[self._vi] @ self.M.T)

    def stiffness(self, q):
        return self._scatter(q.ravel()[self._vi] @ self.K.T)

    def divergence(self, q):
        b = q.ravel()[self._vi] @ self.B.T
        return np.bincount(self._pi.ravel(), b.ravel()).reshape(self.pshape)

    def gradient(self, p):
        """Return B.T p (no minus sign)."""
        return self._scatter(p.ravel()[self._pi] @ self.B)
