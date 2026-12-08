"""Numerical checks independent of the saved large-sheet trajectories."""
import numpy as np
from sheet import AF, BF, LAM, MU, Sheet, gradients, stress, wave
from train import basis, cubature, snapshots


def energy(F, fiber, T):
    M = F.reshape(-1, 2, 2)
    x = np.linalg.norm(M @ np.array(fiber), axis=1)
    J = np.linalg.det(M)
    return (MU/2*((F*F).sum(axis=1)-2-2*np.log(J)) + LAM/2*np.log(J)**2
            + AF/(2*BF)*np.expm1(BF*np.maximum(x*x-1, 0)**2) + T*x)


def check():
    rng = np.random.default_rng(90)
    F = np.eye(2).ravel()+rng.normal(0, .055, (48, 4))
    D = rng.normal(size=F.shape)
    h = 1e-6
    args = ((0.8, 0.6), .22)
    finite = (energy(F+h*D, *args)-energy(F-h*D, *args))/(2*h)
    np.testing.assert_allclose(finite, (stress(F, *args)*D).sum(1), atol=1e-8, rtol=1e-7)
    U, P = snapshots(12)
    T = basis(U)
    ids, weights = cubature(T, P, 40)
    assert np.all(weights > 0) and len(set(ids)) == len(ids) <= 40
    np.testing.assert_allclose(weights.sum(), 1.)
    m = Sheet(2)
    dd = Sheet(2, T, 4)
    sampled = Sheet(2, T, 4, (ids, weights))
    q = rng.normal(0, .0005, dd.nd)
    q[dd.fixed] = 0
    u = np.zeros(m.nd)
    u[m.ids] = dd.local(q).reshape(4, -1)
    np.testing.assert_allclose(m.local(u), dd.local(q), atol=1e-14)
    R = m.residual(u, wave(m.xy, .33))
    # Split the global FEM force equally among copies of each shared node.
    local_force = (R/np.bincount(m.ids.ravel()))[m.ids]
    projected = np.bincount(dd.ids.ravel(), (local_force@T).ravel())
    projected[dd.fixed] = 0
    np.testing.assert_allclose(projected, dd.residual(q, wave(dd.xy, .33)), atol=1e-12)
    for model in (m, dd, sampled):
        zero = np.zeros(model.nd)
        np.testing.assert_allclose(model.residual(zero, 0.), 0., atol=1e-14)
        active = wave(model.sites, .3)
        u0, _, _ = model.solve(active)
        assert np.max(abs(model.residual(u0, active))) < 1e-9
        assert np.min(np.linalg.det(gradients(model.local(u0)).reshape(-1, 2, 2))) > 0
    # Compare static condensation with the full projected reference operator.
    from sheet import B, H, area, assemble, dofs, tri
    G = B@T[dofs(tri)]
    K = assemble(dd.ids, area*(G.transpose(0, 2, 1)@H@G).sum(0), dd.nd)
    K += assemble(dd.ids[dd.right], dd.edge.T@(dd.sw[:, None]*dd.edge), dd.nd)
    rhs = K@q
    rhs[dd.fixed] = 0
    np.testing.assert_allclose(dd.correction(rhs), q, atol=1e-12)
    print('PASS: stress derivative, quadrature, continuity, Galerkin projection, equilibrium and condensation')


if __name__ == "__main__":
    check()
