"""Independent consistency checks for the sampled and full formulations."""

import numpy as np

import rod
from benchmark import FORCE, MOMENT
from rod import DS, N, Rod, centerline, fields, material, reference, run, strains


def check():
    d = np.load("rod_fields.npz")
    V, idx, w = d["basis"], d["ids"], d["weights"]
    np.testing.assert_allclose(V.T @ V, np.eye(V.shape[1]), atol=1.0e-12)
    for k in range(len(idx)):
        x = (np.arange(N) + 0.5) / N
        np.testing.assert_allclose((x[idx] ** k) @ w, (x**k).sum(), atol=1.0e-11)
    rng = np.random.default_rng(47)
    x = fields(reference(1))
    k0 = strains(x)
    x += 0.23 * rng.standard_normal(x.shape)
    dx = rng.standard_normal(x.shape)
    eps = 1.0e-6
    f = rng.normal(size=(len(x), 3))
    _, g, K = material(x, k0, f)
    a, b, _ = material(x + eps * dx, k0, f)
    c, h, _ = material(x - eps * dx, k0, f)
    np.testing.assert_allclose((a - c) / (2 * eps), (g * dx).sum(1), atol=2.0e-8)
    np.testing.assert_allclose(
        (b - h) / (2 * eps), np.einsum("nij,nj->ni", K, dx), atol=4.0e-8
    )
    rest = reference(2)
    full, coarse = Rod(rest), Rod(rest, V)
    q = rng.normal(size=coarse.nd) * 0.0001
    q[:3] = 0
    u = coarse.recover(q) - rest
    v = coarse.A @ q[coarse.ids[0]]
    np.testing.assert_allclose(u[: N + 1], v, atol=1.0e-14)
    P = np.zeros((full.nd, coarse.nd))
    for i, cols in enumerate(coarse.ids):
        P[i * N * 3 : i * N * 3 + 3 * (N + 1), cols] = coarse.A.reshape(-1, len(cols))

    def system(m, a):
        e, r, B = m.assemble(a, np.broadcast_to(FORCE, (len(m.x0), 3)), MOMENT)
        H = np.zeros((m.nd, m.nd))
        for i, row in enumerate(B):
            j = np.arange(m.nd - i)
            H[i + j, j] = H[j, i + j] = row[: m.nd - i]
        return e, r, H

    E, R, H = system(full, P @ q)
    e, r, h = system(coarse, q)
    np.testing.assert_allclose(e, E, atol=1.0e-11)
    np.testing.assert_allclose(r, P.T @ R, atol=1.0e-10)
    np.testing.assert_allclose(h, P.T @ H @ P, atol=1.0e-9)
    assert (
        np.linalg.norm(d["sampled"][-1] - d["full"][-1])
        / np.linalg.norm(d["full"][-1] - centerline(d["rest"]))
        < 1.0e-4
    )
    print(
        "Material derivatives, projection, shared interfaces, weights and transfer passed."
    )
    patches = (len(d["rest"]) - 1) // N
    try:
        rod.N = 2 * N
        rod.DS = DS / 2
        fine, _, _ = run(Rod(reference(patches)), FORCE, MOMENT, len(d["full"]))
    finally:
        rod.N = N
        rod.DS = DS
    diff = np.linalg.norm(fine[-1, ::2] - d["full"][-1]) / np.linalg.norm(
        fine[-1, ::2] - centerline(d["rest"])
    )
    print("Full-model mesh refinement change", diff)
    assert diff < 1.0e-3


if __name__ == "__main__":
    check()
