"""Check energy derivatives, global conformity, Galerkin projection and transfer."""

from tissue import (
    Model,
    train_basis,
    training,
    np,
    edges,
    area,
    areas,
    error,
    aspect,
)


def check():
    rng = np.random.default_rng(77)
    samples = training()
    T = train_basis(samples, 5, 24)
    F = Model(2)
    R = Model(2, T, 5)
    p = np.array([0.01, 0.03, 0.04, 0.05])
    q = np.zeros(R.nd)
    q[R.free] = rng.normal(size=len(R.free)) * 0.0002
    W = R.local(q)
    np.testing.assert_allclose(W[0, edges[1]], W[1, edges[3]], atol=1e-13)
    np.testing.assert_allclose(W[0, edges[2]], W[2, edges[0]], atol=1e-13)
    np.testing.assert_allclose(W[0, edges[3]], 0, atol=1e-13)
    assert abs(area.sum() + areas(W[:1] * 0)[0] - aspect) < 1.0e-13
    u = np.zeros(F.nd)
    u[F.ids] = W.reshape(4, -1)

    def test(model, z):
        f, K, _ = model.assemble(z, p)
        d = rng.normal(size=len(z))
        h = 1.0e-7
        grad = (model.assemble(z + h * d, p)[0] - model.assemble(z - h * d, p)[0]) / (
            2 * h
        )
        assert np.linalg.norm(K @ d - grad) / np.linalg.norm(grad) < 1.0e-8
        return f, K

    f, K = test(F, u)
    b, A = test(R, q)
    P = np.zeros((F.nd, R.nd))
    for i, j in zip(F.ids, R.ids):
        P[np.ix_(i, j)] = T
    np.testing.assert_allclose(P.T @ f, b, atol=1.0e-12)
    np.testing.assert_allclose(P.T @ (K @ P), A.toarray(), atol=1.0e-11)
    # Compare one condensed solve with its uncondensed Newton system.
    _, S, _, E, g = R.assemble(q, p, condense=True)
    z = np.zeros_like(q)
    j = R.interface
    z[j] = np.linalg.solve(S.toarray()[np.ix_(j, j)], g[j])
    z[R.internal] = E[:, :, -1] - (E[:, :, :-1] @ z[R.boundary][:, :, None])[:, :, 0]
    np.testing.assert_allclose((A @ z)[R.free], b[R.free], atol=1.0e-11)
    from hyper import Sampled, fit, chord, full_chord

    ids, w = fit(samples, T, 96)
    assert len(np.unique(ids)) == len(ids) == 96 and np.all(w > 0)
    H = Sampled(2, T, 5, (ids, w))
    test(H, q)
    all_points = Sampled(2, T, 5, (np.arange(len(area)), np.ones(len(area))))
    full_r, full_K, _ = all_points.assemble(q, p)
    np.testing.assert_allclose(full_r, b, atol=1e-12)
    np.testing.assert_allclose(full_K.toarray(), A.toarray(), atol=1e-11)
    for solver, model in [(chord, H), (full_chord, F)]:
        u0, _ = model.solve(p * 0.4)
        u1, _ = solver(model, p * 0.4, np.zeros(model.nd))
        assert error(model.local(u0), model.local(u1)) < 1.0e-6
    from interface import Accelerated, Ordered, Coarse
    from kernel import product, material

    for model, solve in [(H, chord), (F, full_chord)]:
        ref, _ = model.solve(0.4 * p)
        for order in (Ordered, Accelerated):
            z, info = solve(model, 0.4 * p, np.zeros(model.nd), order(model))
            assert error(model.local(ref), model.local(z)) < 1.0e-6
            residual = model.assemble(z, 0.4 * p)[0]
            assert abs(residual[model.free]).max() < 1.0e-9
    # Exercise sharing on a nontrivial grid and check the ungrouped residual.
    big = Sampled(7, T, 5, (ids, w))
    load = np.repeat(np.linspace(0.003, 0.018, 7), 7)
    plan = Coarse(big)
    assert len(plan.groups[0]) < big.nc
    z, _ = chord(big, load, np.zeros(big.nd), plan)
    z, _ = chord(big, load * 2, z, plan)
    assert abs(big.assemble(z, load * 2)[0][big.free]).max() < 1.0e-9
    M = rng.normal(size=(10, 4, 20)) * 0.01
    from tissue import lam

    FF = M.copy()
    J, coeff, stress = material(FF, lam)
    det = FF[:, 0] * FF[:, 3] - FF[:, 1] * FF[:, 2]
    np.testing.assert_allclose(J, det, atol=1.0e-14)
    np.testing.assert_allclose(coeff, (lam * np.log(det) - 1) / det, atol=1.0e-14)
    np.testing.assert_allclose(
        stress,
        FF + coeff[:, None, :] * FF[:, ::-1] * np.array([1, -1, -1, 1])[None, :, None],
        atol=1.0e-14,
    )
    D = rng.normal(size=(8, 9))
    np.testing.assert_allclose(product(D, D, True), D @ D.T, atol=1.0e-13)
    assert error(W, W) == 0
    print(
        "PASS: geometry, clamp, continuity, tangent differences, Galerkin projection, static condensation, sampled tangent, full-rule recovery, modified Newton, ordered solves, grouped preconditioning and material kernels"
    )


if __name__ == "__main__":
    check()
