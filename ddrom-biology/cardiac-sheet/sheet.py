"""Quasi-static, dimensionless, fiber-reinforced sheet on a tiled P1 mesh."""
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

S = 8  # subdivisions along each side of a unit patch
MU, LAM, AF, BF = 1., 4., 0.45, 3.
PEAK, WIDTH, SPRING = 0.30, 0.115, 0.8
y, x = np.indices((S + 1, S + 1))
X = np.column_stack((x.ravel(), y.ravel())) / S
grid = np.arange(len(X)).reshape(x.shape)
edges = np.array([grid[0], grid[:, -1], grid[-1], grid[:, 0]])
corners = grid[[0, 0, -1, -1], [0, -1, -1, 0]]
a = grid[:-1, :-1].ravel()
# The right-angle vertex is listed first. Both legs point along coordinate axes.
tri = np.vstack([np.c_[a, a+1, a+S+1],
                 np.c_[a+S+2, a+S+1, a+1]])
scale = np.repeat([S, -S], S*S)
area = 0.5 / S**2
centers = X[tri].mean(axis=1)
B = np.kron([[-1., 1., 0.], [-1., 0., 1.]], np.eye(2))[[0, 2, 1, 3]] * S
eye = np.eye(2).ravel()
# Hessian of the isotropic energy at F = I, used only as a fixed solver metric.
H = MU * (np.eye(4) - np.eye(4)[::-1] * [1, -1, -1, 1]) + (MU+LAM)*np.outer(eye, eye)


def dofs(i):
    return (2*i[..., None] + np.arange(2)).reshape(*i.shape[:-1], -1)


def stress(F, fiber, tension):
    """Nominal stress in row-major order. Arrays have shape (patch, point)."""
    a, b, c, d = np.moveaxis(F, -1, 0)
    J = a*d - b*c
    if not np.all(J > 0):
        raise ValueError("Nonpositive deformation determinant")
    h = (LAM*np.log(J) - MU)/J
    u, v = fiber
    p, q = a*u+b*v, c*u+d*v
    stretch2 = p*p+q*q
    e = np.maximum(stretch2-1., 0.)
    g = 2*AF*e*np.exp(BF*e*e) + tension/np.sqrt(stretch2)
    return np.stack((MU*a+h*d+g*p*u, MU*b-h*c+g*p*v,
                     MU*c-h*b+g*q*u, MU*d+h*a+g*q*v), axis=-1)


def assemble(ids, stiffness, size):
    shape = (*ids.shape, ids.shape[-1])
    rows = np.broadcast_to(ids[..., None], shape)
    values = np.broadcast_to(stiffness, shape)
    return coo_matrix((values.ravel(), (rows.ravel(), rows.swapaxes(-1, -2).ravel())),
                      shape=(size, size)).tocsc()


def gradients(local):
    """Full quadrature, including triangles omitted by a sampling rule."""
    return eye + ((local[:, tri[:, 1:]] - local[:, tri[:, :1]])
                  * scale[None, :, None, None]).swapaxes(-1, -2).reshape(len(local), -1, 4)


def coordinates(n):
    ij = np.indices((n, n))[::-1].reshape(2, -1).T
    return (ij[:, None, :] + centers)/n


def wave(xy, phase):
    return PEAK*np.exp(-0.5*((xy[..., 0]-phase)/WIDTH)**2)


def fibers(xy):
    theta = np.deg2rad(55)*(2*xy[..., 1]-1)
    return np.cos(theta), np.sin(theta)


class Sheet:
    def __init__(self, n, basis=None, k=0, rule=None):
        self.n, self.T = n, basis
        self.xy = coordinates(n)
        self.points, self.weights = (np.arange(len(tri)), np.full(len(tri), area)) if rule is None else rule
        self.sites = self.xy[:, self.points]
        self.fiber = fibers(self.sites)
        i, j = np.indices((n, n))[::-1].reshape(2, -1, 1)
        w = n*S+1
        self.nodes = (j*S+y.ravel())*w + i*S+x.ravel()
        if basis is None:
            self.nd = 2*w*w
            self.fixed = dofs(np.arange(w)*w)
            self.conn = self.nodes[:, tri]
            self.ids_conn = dofs(self.conn).ravel()
            self.ids = dofs(self.nodes)
            self.right = 2*(np.arange(1, w+1)*w-1)
            K = assemble(dofs(self.conn.reshape(-1, 3)), area*(B.T@H@B), self.nd)
        else:
            v = n+1
            c = dofs(j*v+i+np.array([0, 1, v+1, v]))
            edges_id = np.hstack((j*n+i, n*v+j*v+i+1, (j+1)*n+i, n*v+j*v+i))
            e = (2*v*v+edges_id[..., None]*k+np.arange(k)).reshape(n*n, -1)
            self.b = 8+4*k
            r = basis.shape[1]-self.b
            ntrace = 2*v*v+2*n*v*k
            self.ntrace = ntrace
            self.nd = ntrace+n*n*r
            self.ids = np.c_[c, e, ntrace+np.arange(n*n*r).reshape(n*n, r)]
            self.fixed = np.r_[dofs(np.arange(v)*v), e[::n, 3*k:].ravel()]
            self.right = np.arange(n-1, n*n, n)
            self.edge = basis[2*edges[1]]
            G = (B @ basis[dofs(tri)]) * np.sign(scale)[:, None, None]
            self.G = G[self.points].reshape(-1, basis.shape[1])
            # Exact reference stiffness even when the nonlinear force is sampled.
            patch = area*(G.transpose(0, 2, 1) @ H @ G).sum(0)
            self.E = np.linalg.solve(patch[self.b:, self.b:], patch[self.b:, :self.b])
            self.inv = np.linalg.inv(patch[self.b:, self.b:])
            self.boundary = self.ids[:, :self.b]
            self.inner = self.ids[:, self.b:]
            schur = patch[:self.b, :self.b]-patch[:self.b, self.b:]@self.E
            K = assemble(self.boundary, schur, ntrace)
        # Horizontal distributed springs on the right, trapezoidal end weights.
        self.sw = np.full((w if basis is None else S+1), SPRING/(n*S))
        self.sw[[0, -1]] *= 0.5
        if basis is None:
            diag = np.zeros(self.nd)
            diag[self.right] = self.sw
            K += diags(diag, format="csc")
        else:
            L = self.edge[:, :self.b]
            assert not self.edge[:, self.b:].any()
            K += assemble(self.boundary[self.right], L.T@(self.sw[:, None]*L), ntrace)
        self.free = np.setdiff1d(np.arange(K.shape[0]), self.fixed)
        self.factor = splu(K[self.free, :][:, self.free], permc_spec="MMD_AT_PLUS_A",
                            diag_pivot_thresh=0., options={"SymmetricMode": True})

    def local(self, u):
        a = u[self.ids]
        return (a if self.T is None else a@self.T.T).reshape(self.n**2, -1, 2)

    def residual(self, u, active):
        if self.T is None:
            F = gradients(self.local(u))
            P = stress(F, self.fiber, active)*((scale*area)[None, :, None])
            px, py = P[..., ::2], P[..., 1::2]
            f = np.stack((-px-py, px, py), axis=2)
            R = np.bincount(self.ids_conn, f.ravel(), minlength=self.nd)
            R[self.right] += self.sw*u[self.right]
        else:
            z = u[self.ids]
            F = eye + (z@self.G.T).reshape(self.n**2, -1, 4)
            P = stress(F, self.fiber, active)*self.weights[None, :, None]
            f = P.reshape(self.n**2, -1) @ self.G
            f[self.right] += ((z[self.right]@self.edge.T)*self.sw) @ self.edge
            R = np.bincount(self.ids.ravel(), f.ravel(), minlength=self.nd)
        R[self.fixed] = 0
        return R

    def correction(self, R):
        """Apply the fixed reference tangent inverse with exact local condensation."""
        du = np.zeros_like(R)
        if self.T is None:
            du[self.free] = self.factor.solve(R[self.free])
        else:
            g = R[:self.ntrace] - np.bincount(
                self.boundary.ravel(), (R[self.inner] @ self.E).ravel())
            du[self.free] = self.factor.solve(g[self.free])
            du[self.inner] = R[self.inner]@self.inv.T-du[self.boundary]@self.E.T
        return du

    def solve(self, active, u=None, tol=1e-9):
        """Modified Newton with depth-four Anderson mixing on the corrections."""
        u = np.zeros(self.nd) if u is None else u.copy()
        history = []
        for it in range(65):
            R = self.residual(u, active)
            norm = np.max(abs(R))
            if norm < tol:
                return u, it, float(norm)
            step = self.correction(R)
            trial = u-step
            if history:
                D = np.stack([s-step for s, _ in history])
                A = D@D.T
                coeff = np.linalg.solve(A+1e-12*np.trace(A)*np.eye(len(D)), -D@step)
                trial = trial+coeff@np.stack([v-trial for _, v in history])
            history = (history+[(step, u-step)])[-4:]
            u = trial
        raise RuntimeError(f"Equilibrium iteration stalled at residual {norm:g}")


def run(model, phases):
    start = perf_counter()
    states, records = [], []
    prev = last = None
    for phase in phases:
        guess = last if prev is None else 2*last-prev
        u, it, res = model.solve(wave(model.sites, phase), guess)
        states.append(model.local(u))
        records.append((it, res))
        prev, last = last, u
    return states, records, perf_counter()-start
