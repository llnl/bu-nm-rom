"""Stacked, guided lattice. One symmetric half per pair, independent across pairs."""

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from scipy.linalg import lu_factor, lu_solve
from solid import Solid, arch, dofs, H, PLATE, MU, LAM
from direct_points import kernels, multiply
from fit_contact import PATH, DEST
from time import perf_counter
from benchmark_contact import STEPS

OUT = DEST / "scale1000"


class Strut:
    def __init__(self, reduced):
        x, e, ijk = arch(2)
        self.body = b = Solid(x, e)
        self.rom = reduced
        self.inside = ii = dofs(np.flatnonzero((ijk[:, 2] > 0) & (ijk[:, 2] < 24)))
        edge = dofs(np.flatnonzero((ijk[:, 2] == 0) | (ijk[:, 2] == 24)))
        self.top = top = 3 * np.flatnonzero(ijk[:, 2] == 24) + 2
        skin = np.flatnonzero((ijk[:, 0] == 0) & (ijk[:, 2] > 0) & (ijk[:, 2] < 24))
        self.gap = x[skin, 0]
        self.skin = 3 * skin
        self.lift = np.zeros(b.nd)
        self.lift[top] = 1.0
        if reduced:
            z = np.load(PATH / "basis.npz")
            w = np.load(DEST / "rules.npz")["512"]
            ix = np.flatnonzero(w)
            assert len(ix) == 512 and w.min() >= 0
            self.w = np.ascontiguousarray(w[ix] * b.w.ravel()[ix])
            self.lift[ii] = z["lift"] @ self.lift[edge]
            self.V = V = np.zeros((b.nd, 46))
            V[ii, :-1] = z["basis"]
            V[:, -1] = self.lift
            self.C = V[self.skin]
            self.G = np.ascontiguousarray(
                np.einsum(
                    "qair,qaj->qijr",
                    V.reshape(-1, 3, 46)[e[ix // 8]],
                    b.G[ix // 8, ix % 8],
                ).reshape(-1, 46)
            )
            self.GT = self.G.T.copy()
            self.lib = kernels()
            self.Y = np.empty_like(self.G)
        else:
            self.C = np.zeros((len(skin), len(ii) + 1))
            self.C[np.arange(len(skin)), np.searchsorted(ii, self.skin)] = 1
        self.rank = self.C.shape[1] - 1
        # Elastic lateral support at the center node of each crown.
        crown = 3 * np.flatnonzero(np.all(ijk == [1, 1, 12], axis=1))[0] + 1
        if reduced:
            self.brace = self.V[crown]
            self.Kbrace = 20 * np.outer(self.brace, self.brace)
        else:
            self.crown = crown
            self.Kbrace = sp.csr_matrix(
                ([20.0], ([crown], [crown])), shape=(b.nd, b.nd)
            )

    def recover(self, a):
        if self.rom:
            return a @ self.V.T
        u = a[:, -1:] * self.lift
        u[:, self.inside] = a[:, :-1]
        return u

    def batch(self, a, tangent):
        if not self.rom:
            self.u = self.recover(a)
            return
        import ctypes as ct

        val = np.empty((len(self.G), len(a)))
        multiply(self.G, a.T.copy(), val)
        self.inv = np.empty((len(a), len(self.w), 10)) if tangent else None
        j = ct.c_double()
        W = self.lib.response(
            len(self.w),
            len(a),
            val.ctypes.data,
            self.w.ctypes.data,
            MU,
            LAM,
            ct.byref(j),
            self.inv.ctypes.data if tangent else None,
        )
        if not np.isfinite(W):
            raise ValueError("inverted sampled element")
        f = np.empty((a.shape[1], len(a)))
        multiply(self.GT, val, f)
        self.f = f.T.copy() + 20 * (a @ self.brace)[:, None] * self.brace

    def local(self, i, tangent):
        if self.rom:
            K = None
            if tangent:
                self.lib.action(
                    len(self.w),
                    46,
                    self.G.ctypes.data,
                    self.inv[i].ctypes.data,
                    self.w.ctypes.data,
                    MU,
                    LAM,
                    self.Y.ctypes.data,
                )
                K = np.empty((46, 46))
                multiply(self.GT, self.Y, K)
                K += self.Kbrace
            return self.f[i], K
        _, f, K, _, _ = self.body.eval(self.u[i], tangent)
        f[self.crown] += 20 * self.u[i, self.crown]
        if tangent:
            K = K + self.Kbrace
            ii = self.inside
            b = K @ self.lift
            K = (K[ii][:, ii].tocsc(), b[ii], b[self.top].sum())
        return np.concatenate((f[self.inside], [f[self.top].sum()])), K


class Local:
    """Condense interior and active multipliers onto one shortening coordinate."""

    def __init__(self, K, C, rom):
        self.C = C
        self.m = len(C)
        if rom:
            self.b = K[:-1, -1]
            k = K[-1, -1]
            self.lu = lu_factor(
                np.block(
                    [
                        [K[:-1, :-1], -C[:, :-1].T],
                        [-C[:, :-1], np.zeros((len(C), len(C)))],
                    ]
                ),
                check_finite=False,
            )
            self.sparse = False
        else:
            A, self.b, k = K
            if len(C):
                D = sp.csc_matrix(C[:, :-1])
                A = sp.bmat([[A, -D.T], [-D, None]], format="csc")
            self.lu = splu(A, permc_spec="MMD_AT_PLUS_A")
            self.sparse = True
        self.cross = np.concatenate((self.b, -C[:, -1]))
        self.slope = self.solve(-self.cross)
        self.k = k + self.cross @ self.slope

    def solve(self, r):
        return (
            self.lu.solve(r)
            if self.sparse
            else lu_solve(self.lu, r, check_finite=False)
        )


class Stack:
    def __init__(self, shape, rom, link=0.15):
        self.shape = shape
        nx, ny, nz = shape
        self.s = Strut(rom)
        self.n = n = nx * ny * nz
        self.area = p = nx * ny
        self.height = H * nz + PLATE * (nz - 1)
        # Each pair connects two guided junctions. B maps internal heights to extensions.
        self.B = sp.kron(
            sp.diags([np.ones(nz - 1), -np.ones(nz - 1)], [0, -1], shape=(nz, nz - 1)),
            sp.eye(p),
            format="csr",
        )
        X, Y = np.indices((nx, ny)).reshape(2, -1)

        def ramp(v):
            return 2 * v / max(1, v.max()) - int(v.max() > 0)

        self.drive = -self.height * (1 + 0.14 * ramp(Y) + 0.04 * ramp(X))
        self.offset = np.zeros(n)
        self.offset[-p:] = self.drive

        def lap(k):
            if k == 1:
                return sp.csr_matrix((1, 1))
            D = sp.diags([-1.0, 1.0], [0, 1], shape=(k - 1, k))
            return D.T @ D

        self.L = link * sp.kron(
            sp.eye(nz - 1), sp.kronsum(lap(ny), lap(nx)), format="csr"
        )
        self.q = np.zeros((n, self.s.rank))
        self.h = np.zeros(n - p)
        self.active = np.zeros((n, len(self.s.gap)), bool)
        self.builds = 0

    def step(self, strain):
        s = self.s
        n = self.n
        for outer in range(24):
            inds = [np.flatnonzero(a) for a in self.active]
            last = np.inf
            fresh = True
            for it in range(45):
                d = self.B @ self.h + strain * self.offset
                a = np.column_stack((self.q, d))
                gaps = s.gap + a @ s.C.T
                fresh = fresh or it % 10 == 0
                s.batch(a, fresh)
                if fresh:
                    factors = []
                    self.builds += 1
                top = np.empty(n)
                force = np.empty_like(a)
                load = np.zeros_like(gaps)
                parts = []
                for i, act in enumerate(inds):
                    f, K = s.local(i, fresh)
                    force[i] = f
                    if fresh:
                        factors.append(Local(K, s.C[act], s.rom))
                    fac = factors[i]
                    v = fac.solve(np.concatenate((-f[:-1], gaps[i, act])))
                    top[i] = f[-1] + fac.cross @ v
                    parts.append(v)
                if fresh:
                    k = np.array([fac.k for fac in factors])
                    solve = splu((self.B.T @ sp.diags(2 * k) @ self.B + self.L).tocsc())
                dh = solve.solve(-2 * (self.B.T @ top) - self.L @ self.h)
                dd = self.B @ dh
                dq = np.empty_like(self.q)
                for i, act in enumerate(inds):
                    v = parts[i] + factors[i].slope * dd[i]
                    dq[i] = v[: s.rank]
                    load[i, act] = v[s.rank :]
                residual = force - load @ s.C
                balance = 2 * (self.B.T @ residual[:, -1]) + self.L @ self.h
                rel = max(abs(residual[:, :-1]).max(), abs(balance).max())
                if rel < 2e-9 and np.max(abs(gaps[self.active]), initial=0) < 1e-10:
                    break
                self.h += dh
                self.q += dq
                fresh = rel > last * 0.4
                last = rel
            else:
                raise RuntimeError(("Newton", strain, outer, rel))
            new = load > 1e-8
            lines = gaps.reshape(-1, 23)
            rows = np.arange(len(lines))
            hit = lines.argmin(axis=1)
            new.reshape(-1, 23)[rows, hit] |= lines[rows, hit] < -5e-10
            if np.array_equal(new, self.active):
                break
            self.active = new
        else:
            raise RuntimeError(("contact", strain))
        return (
            a,
            load,
            dict(
                strain=float(strain),
                force_N=float(-2 * residual[-self.area :, -1].sum()),
                contact_N=float(load.sum()),
                active=int(new.sum()),
                residual=float(rel),
                min_gap_mm=float(2 * gaps.min()),
                passes=outer + 1,
                builds=self.builds,
            ),
        )

    def cycle(self, steps):
        prev = None
        for j, t in enumerate(steps):
            if j >= 2:
                ratio = (t - steps[j - 1]) / (steps[j - 1] - steps[j - 2])
                if abs(ratio) <= 2:
                    self.q += ratio * (self.q - prev[0])
                    self.h += ratio * (self.h - prev[1])
            if j and (j == 1 or abs(ratio) > 2):
                dh = np.outer(
                    np.arange(1, self.shape[2]) / self.shape[2], self.drive
                ).ravel() * (t - steps[j - 1])
                self.h += dh
                if not self.s.rom:
                    extension = self.B @ dh + (t - steps[j - 1]) * self.offset
                    self.q += (
                        extension[:, None]
                        * self.s.body.x[self.s.inside // 3, 2]
                        * (self.s.inside % 3 == 2)
                        / H
                    )
            a, l, row = self.step(t)
            if j:
                prev = old
            old = self.q.copy(), self.h.copy()
            yield a, l, self.h.copy(), row
