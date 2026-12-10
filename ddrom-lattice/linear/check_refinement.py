"""Independent mesh, equilibrium and field checks on archived transfer results."""

import json
import numpy as np
from compression import solve
from ddfem import Geometry, System, Cell, metrics
from refinement import OUT, transfer, ROOT
from iterative import ExactIterative


def check():
    old = np.load(ROOT / "basis.npz")["modes"]
    for r in (6, 9, 12, 15, 18):
        basis = np.load(OUT / f"bases_{r}.npz")
        v = basis["trained13"]
        width = r // 3 + 1
        assert v.shape == (3 * width**2, 13)
        np.testing.assert_allclose(v.T @ v, np.eye(13), atol=1e-12)
        w = transfer(old, width)
        np.testing.assert_allclose(w.T @ w, np.eye(10), atol=1e-12)
        # Interpolation must reproduce each rigid displacement.
        np.testing.assert_allclose(w @ (w.T @ v[:, :6]), v[:, :6], atol=1e-12)
    c = Cell(12)
    v = np.load(OUT / "bases_12.npz")["trained13"]
    g = Geometry(2, c)
    xyz, _, u, _, _ = solve(resolution=12)
    np.testing.assert_allclose(xyz, g.xyz, atol=1e-14)
    np.testing.assert_allclose(System(g, c).solve("uniform"), u.ravel(), atol=1e-13)
    # Test exact recovery and the CG path on an independent mesh assembly.
    for model in (
        System(g, c, c.operators(np.eye(c.face_size))),
        ExactIterative(g, c, v, c.operators(v)),
    ):
        np.testing.assert_allclose(model.solve("uniform"), u.ravel(), atol=1e-13)
    large = np.load(OUT / "transfer_10.npz")
    g = Geometry(10, c)
    np.testing.assert_allclose(g.xyz, large["xyz"])
    ref = large["reference"].ravel()
    dd = large["ddfem"].ravel()
    # Reassemble nodal forces using the original solid stiffness. No Schur
    # operator or reduced basis enters this equilibrium check.
    f = np.bincount(g.ids.ravel(), (ref[g.ids] @ c.k).ravel(), minlength=g.size)
    free = np.ones(g.size, dtype=bool)
    free[g.fixed] = False
    residual = np.linalg.norm(f[free]) / np.linalg.norm(f[~free])
    assert residual < 1e-8
    assert abs(f[3 * g.top + 2].sum() + f[3 * g.bottom + 2].sum()) < 1e-7
    report = json.loads((OUT / "study.json").read_text())
    saved = report["tests"]["10_12"]["methods"]["trained13"]["cases"]["eccentric"]
    for key, value in metrics(g, c, ref, dd).items():
        np.testing.assert_allclose(value, saved[key], rtol=1e-8, atol=1e-12)
    print(
        "Relative free-force residual on the 1,000-cell full-order solution", residual
    )
    print("Refinement and transfer checks passed.")


if __name__ == "__main__":
    check()
