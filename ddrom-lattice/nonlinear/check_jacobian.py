"""Check the projected nonlinear tangent, rule fits and independent equilibria."""

import json
import numpy as np
from check_eqp import audit_cases
from jacobian_eqp import (
    Cell,
    Material,
    PITCH,
    LAM,
    MU,
    DEST,
    OUT,
    operators,
    tangent,
    systems,
)
from run_jacobian import KEYS, profile


def check_tangent(c, basis):
    mat, nodes, grad, lift, D = operators(c, basis)
    rng = np.random.default_rng(47)
    h = rng.normal(scale=0.04, size=(len(nodes), 3, 3))
    d = D.transpose(2, 0, 1).reshape(-1, len(nodes), 3, 3)
    a = tangent(h, d).reshape(len(d), len(nodes), 9).transpose(1, 2, 0)
    K = (D.transpose(0, 2, 1) @ a).sum(axis=0) * mat.weight
    assert np.linalg.norm(K - K.T) < 1e-12 * np.linalg.norm(K)

    def residual(H):
        F = H + np.eye(3)
        P = (
            (LAM * np.log(np.linalg.det(F)) - MU)[:, None, None]
            * np.linalg.inv(F).transpose(0, 2, 1)
            + (MU - LAM * H.trace(axis1=1, axis2=2))[:, None, None] * np.eye(3)
            - MU * H.transpose(0, 2, 1)
        )
        return np.einsum("qir,qi->r", D, P.reshape(len(nodes), 9)) * mat.weight

    for _ in range(3):
        v = rng.normal(size=len(K))
        v /= np.max(abs(D @ v))
        dh = (D @ v).reshape(h.shape)
        eps = 1e-5
        fd = (residual(h + eps * dh) - residual(h - eps * dh)) / (2 * eps)
        error = np.linalg.norm(fd - K @ v) / np.linalg.norm(fd)
        print("Projected tangent relative difference", error, flush=True)
        assert error < 1e-7


def check():
    c = Cell()
    z = np.load(OUT / "rules.npz")
    original = np.load(DEST / "rules.npz")
    for key in ("face", "bubble", "librom"):
        np.testing.assert_array_equal(z[key], original[key])
    basis = z["face"], z["bubble"]
    check_tangent(c, basis)
    report = json.loads((OUT / "benchmark.json").read_text())
    cap = np.count_nonzero(z["jacobian"])
    for key, ids, R, y in systems(c, basis, z["librom"], cap):
        w = z[key]
        assert np.isfinite(w).all() and min(w) >= 0 and np.count_nonzero(w) == cap
        if key != "force_only":
            np.testing.assert_array_equal(np.flatnonzero(w), ids)
            np.testing.assert_allclose(R @ w[ids], y, rtol=1e-8, atol=1e-9)
    for r in report.values():
        for key in KEYS:
            count = np.count_nonzero(z[key])
            result = r["comparison"][key]
            assert result["points"] == count
            assert len(r["steps"][key]) == 8
            assert result["point_evaluations"] == count * r["cells"] ** 3 * sum(
                row["evaluations"] for row in r["steps"][key]
            )
            for q in ("force_N", "energy_J"):
                np.testing.assert_allclose(
                    result["relative_errors"][q],
                    [
                        abs(a[q] / b[q] - 1)
                        for a, b in zip(
                            r["steps"][key], r["steps"]["full"], strict=True
                        )
                    ],
                )
    audit_cases(
        c,
        Material(c),
        z,
        report,
        OUT,
        KEYS,
        lambda g, r: -g.n * PITCH * profile(g, r["shifted"]),
    )


if __name__ == "__main__":
    check()
