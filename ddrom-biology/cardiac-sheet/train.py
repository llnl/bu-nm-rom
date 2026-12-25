"""Fit a conforming POD map and positive cubature from small sheet solves."""
import numpy as np
from scipy.optimize import nnls
from sheet import B, H, S, X, Sheet, area, centers, corners, dofs, edges, gradients, scale, stress, tri


def snapshots(count=64):
    rng = np.random.default_rng(1827)
    m = Sheet(3)
    x, y = m.xy.transpose(2, 0, 1)
    states, forces = [], []
    for i in range(count):
        # Smooth oblique pulses plus independently varying patch activation.
        angle = rng.uniform(-60, 60) + rng.uniform(-34, 34)*(y-0.5)
        angle += rng.uniform(-15, 15)*(x-0.5)
        if i % 4 == 0:
            angle = rng.uniform(-60, 60, (9, 1)) + 0*x
        theta = np.deg2rad(angle)
        m.fiber = np.cos(theta), np.sin(theta)
        phi = rng.uniform(-np.pi, np.pi)
        d = (x-0.5)*np.cos(phi)+(y-0.5)*np.sin(phi)-rng.uniform(-0.4, 0.4)
        active = rng.uniform(.08, .35)*np.exp(-.5*(d/rng.uniform(.19, 1.4))**2)
        if i % 3 == 0:
            active = rng.uniform(0, .32, (9, 1))+0*x
        u, _, _ = m.solve(active)
        states.append(m.local(u))
        forces.append(stress(gradients(states[-1]), m.fiber, active))
    return np.vstack(states), np.vstack(forces)


def basis(U, k=4, r=8):
    """Share traces with common increasing x/y ordering on opposite edges."""
    x, y = X.T
    lift = np.kron(np.column_stack(((1-x)*(1-y), x*(1-y), x*y, (1-x)*y)), np.eye(2))
    ix = dofs(corners)
    U = U.reshape(len(U), -1)
    residual = U-U[:, ix]@lift.T
    T = np.zeros((X.size, 8+4*k+r))
    T[:, :8] = lift
    for j in range(2):
        idx = dofs(edges[j::2, 1:-1])
        V = np.linalg.svd(residual[:, idx].reshape(-1, idx.shape[1]), full_matrices=False)[2]
        for h, ids in enumerate(idx):
            col = 8+(j+2*h)*k
            T[ids, col:col+k] = V[:k].T
    boundary = dofs(np.unique(edges))
    inner = np.setdiff1d(np.arange(X.size), boundary)
    K = np.zeros((X.size, X.size))
    for ids in dofs(tri):
        K[np.ix_(ids, ids)] += area*(B.T@H@B)
    E = -np.linalg.solve(K[np.ix_(inner, inner)], K[np.ix_(inner, boundary)])
    T[inner, :-r] = E@T[boundary, :-r]
    V = np.linalg.svd(U[:, inner]-U[:, boundary]@E.T, full_matrices=False)[2]
    T[inner, -r:] = V[:r].T
    return T


def cubature(T, P, budget=64):
    """Match projected force snapshots and low-order spatial moments."""
    G = (B@T[dofs(tri)])*np.sign(scale)[:, None, None]
    F = np.einsum('sti,tij->sjt', P, G).reshape(-1, len(tri))
    x, y = centers.T
    moments = np.array([np.ones_like(x), x, y, x*y, x*x, y*y])
    A = np.vstack((F, 10*G.reshape(len(tri), -1).T, 50*moments))
    # Compress the row dimension before greedy nonnegative least squares.
    R = np.linalg.qr(A, mode="r")
    target = R.sum(axis=1)
    residual = target.copy()
    chosen = []
    for _ in range(budget):
        score = (residual@R)/np.linalg.norm(R, axis=0)
        score[chosen] = -np.inf
        chosen.append(int(score.argmax()))
        weights = nnls(R[:, chosen], target)[0]
        residual = target-R[:, chosen]@weights
    use = weights > 1e-12
    weights = weights[use]
    return np.array(chosen)[use], weights/weights.sum()
