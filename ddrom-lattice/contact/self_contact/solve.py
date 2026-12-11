"""Newton active sets with opposed node pairs and exact contact multipliers."""

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from scipy.linalg import solve, orth
from project import Assembly
from solid import Solid, arch, dofs, H, Lattice, OUT


def newton(body, T, u0, q, active, C, tol=2e-9, project=None):
    # T maps independent free increments into the physical mesh.
    D = C[active]
    fscale = 1.0
    for it in range(35):
        u = u0 + T @ q
        W, f, K, J, we = body.eval(u)
        if hasattr(body, "external"):
            f -= body.external
            W -= body.external @ u
        gap = body.gap0[active] + body.C[active] @ u
        r = T.T @ f
        A = project(K) if project is not None else (T.T @ (K @ T)).tocsc()
        if len(active):
            M = sp.bmat([[A, -D.T], [-D, None]], format="csc")
            step = splu(M, permc_spec="MMD_AT_PLUS_A").solve(np.r_[-r, gap])
            dq = step[: len(q)]
            lam = step[len(q) :]
            r = r - D.T @ lam
        else:
            dq = splu(A, permc_spec="MMD_AT_PLUS_A").solve(-r)
            lam = np.empty(0)
        fscale = max(1.0, abs(f[3 * body.top + 2].sum()))
        residual = np.linalg.norm(r) / fscale
        if residual < tol and np.max(abs(gap), initial=0) < 1e-10:
            return q, u, lam, f, W, J, residual, it, we
        # The first KKT correction restores any violated equality.
        du = T @ dq
        for back in range(18):
            a = 0.5**back
            v = body.eval(u + a * du, False)[0]
            if hasattr(body, "external"):
                v -= body.external @ (u + a * du)
            if np.isfinite(v) and (
                np.max(abs(gap), initial=0) > 1e-10
                or v <= W + 1e-4 * a * (f @ du) + 1e-10 * max(W, 1)
            ):
                q = q + a * dq
                break
        else:
            raise RuntimeError(("line search", it, residual))
    raise RuntimeError(("Newton", residual, J))


def run(g, T, steps, contact=True, verbose=True, iteration=newton, predictor=False):
    C = (g.C @ T).tocsr()
    rom = T.shape[1] != g.nd - len(g.fixed)
    project = Assembly(g, T) if rom else None
    q = np.zeros(T.shape[1])
    active = np.array([], int)
    states = []
    loads = []
    log = []
    prev = None
    for strain in steps:
        if predictor:
            start = q
            if prev is not None and delta:
                ratio = (strain - last) / delta
                if abs(ratio) <= 2:
                    q = q + ratio * (q - prev)
            prev, delta, last = start, strain - last if prev is not None else 0, strain
        u0 = strain * (g.lifted if rom else g.drive)
        nit = 0
        for outer in range(25):
            q, u, lam, f, W, J, res, it, we = iteration(
                g, T, u0, q, active, C, project=project
            )
            nit += it
            gap = g.gap0 + g.C @ u
            load = np.zeros(len(gap))
            load[active] = lam
            if not contact:
                break
            # Add the most violated node in each longitudinal line first.
            lines = gap.reshape(-1, 12 * g.m - 1)
            hit = np.argmin(lines, axis=1) + np.arange(len(lines)) * lines.shape[1]
            update = np.union1d(np.flatnonzero(load > 1e-8), hit[gap[hit] < -1e-9])
            if np.array_equal(update, active):
                break
            active = update
        else:
            raise RuntimeError("cycling contact set")
        if rom:
            f = g.reactions.T @ (f - g.C.T @ load)
        elif getattr(g, "projected_contact", False):
            f = f - g.C.T @ load
        states.append(u)
        loads.append(load)
        log.append(
            dict(
                strain=float(strain),
                force_N=float(-f[3 * g.top + 2].sum()),
                bottom_N=float(f[3 * g.bot + 2].sum()),
                energy_Nmm=W,
                min_J=J,
                active=len(active),
                min_gap_mm=float(gap.min()),
                contact_N=float(load.sum()),
                residual=float(res),
                iterations=nit,
                passes=outer + 1,
                plate_energy_Nmm=float(we[: g.nplate].sum()),
            )
        )
        if verbose:
            print(
                round(strain, 4),
                round(log[-1]["force_N"], 4),
                len(active),
                round(gap.min(), 6),
                round(load.sum(), 4),
                nit,
                round(J, 4),
                flush=True,
            )
    return np.array(states), np.array(loads), log


def full(g):
    free = np.setdiff1d(np.arange(g.nd), g.fixed)
    return sp.csc_matrix(
        (np.ones(len(free)), (free, np.arange(len(free)))), shape=(g.nd, len(free))
    )


def train(m=2, rank=42, band=0, states=None):
    x, e, ijk = arch(m)
    b = Solid(x, e)
    b.top = np.flatnonzero(ijk[:, 2] == 12 * m)
    ends = np.flatnonzero((ijk[:, 2] == 0) | (ijk[:, 2] == 12 * m))
    edge = dofs(ends)
    ii = np.setdiff1d(np.arange(b.nd), edge)
    b.fixed = edge
    b.gap0 = np.array([])
    b.C = sp.csr_matrix((0, b.nd))
    T = full(b)
    K = b.eval(np.zeros(b.nd))[2]
    kii = K[ii][:, ii].toarray()
    lift = solve(kii, -K[ii][:, edge].toarray(), assume_a="pos")
    snapshots = []
    for sx, sy, tilt in [
        (0, 0, 0),
        (0.25, 0, 0),
        (-0.25, 0, 0),
        (0, 0.4, 0.25),
        (0, -0.4, -0.25),
        (0, 0, 0.2),
        (0, 0, -0.2),
    ]:
        drive = np.zeros_like(x)
        drive[b.top] = H * np.array([sx, sy, -1.0])
        drive[b.top, 2] += H * tilt * (x[b.top, 1] - 0.5)
        q = np.zeros(len(ii))
        for strain in np.arange(1, 7) * 0.01:
            q, u, *_ = newton(
                b, T, drive.ravel() * strain, q, np.array([], int), b.C @ T
            )
            snapshots.append(u[ii] - lift @ u[edge])
            if states is not None:
                states.append(u.copy())
    # Isolated strut with prescribed end sway and independent transverse dead loads.
    crown = np.flatnonzero((ijk[:, 0] == 0) & (ijk[:, 2] == 6 * m))
    for sy in [-3.4, -2.0, 0.0, 2.0, 3.4]:
        for force in [0.0, 3.0, 6.0, -1.0, -2.0]:
            drive = np.zeros_like(x)
            drive[b.top, 1] = sy
            drive[b.top, 2] = -0.88
            q = np.zeros(len(ii))
            for t in np.arange(1, 11) * 0.1:
                b.external = np.zeros(b.nd)
                if force < 0:
                    b.external[3 * crown[0 if force == -1 else -1]] = 3.5 * t
                else:
                    b.external[3 * crown] = force * t / len(crown)
                q, u, *_ = newton(
                    b, T, drive.ravel() * t, q, np.array([], int), b.C @ T
                )
                snapshots.append(u[ii] - lift @ u[edge])
                if states is not None:
                    states.append(u.copy())
    # Reverse the ends to include both orientations of the same component.
    mirror = np.arange(len(x)).reshape(m + 1, m + 1, -1)[:, :, ::-1].ravel()
    inv = np.searchsorted(ii, dofs(mirror)[ii])
    snapshots = np.array(snapshots)
    snapshots = np.vstack([snapshots, snapshots[:, inv] * np.where(ii % 3 == 2, -1, 1)])
    U, s, _ = np.linalg.svd(np.array(snapshots).T, full_matrices=False)
    basis = U[:, :rank]
    if band >= 0:
        # Linear flexibility under unit forces on inner face nodes near the crown.
        pts = np.flatnonzero((ijk[:, 0] == 0) & (abs(ijk[:, 2] - 6 * m) <= band))
        B = np.eye(len(ii))[:, np.searchsorted(ii, 3 * pts)]
        flex = solve(kii, B, assume_a="pos")
        basis = orth(np.column_stack([basis, flex]))
    return dict(lift=lift, basis=basis, singular=s, rank=rank, band=band, m=m)


def reduced(g, z):
    assert g.m == z["m"]
    p = dofs(g.plate)
    idx = np.full(g.nd, -1, int)
    idx[p] = np.arange(len(p))
    I = [p]
    J = [idx[p]]
    V = [np.ones(len(p))]
    count = len(p)
    g.lifted = g.drive.copy()
    g.reactions = sp.eye(g.nd, format="lil")
    for ids, sign in g.parts:
        edge = dofs(ids[g.ends])
        ii = dofs(ids[g.inner])
        scale = np.array([sign, 1.0, 1.0])
        H0 = z["lift"] * scale[ii % 3, None] * scale[edge % 3]
        basis = z["basis"] * scale[ii % 3, None]
        g.lifted[ii] = H0 @ g.drive[edge]
        g.reactions[np.ix_(ii, edge)] = H0
        mask = idx[edge] >= 0
        a = np.column_stack([H0[:, mask], basis])
        cols = np.r_[idx[edge[mask]], count + np.arange(basis.shape[1])]
        I.append(np.repeat(ii, len(cols)))
        J.append(np.tile(cols, len(ii)))
        V.append(a.ravel())
        count += basis.shape[1]
    g.reactions = g.reactions.tocsr()
    return sp.csr_matrix(
        (np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(g.nd, count)
    )
