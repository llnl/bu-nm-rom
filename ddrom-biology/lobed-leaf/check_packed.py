"""Cross-check packed native and NumPy operators, and verify independent equilibrium residuals."""

import json
from pathlib import Path

import numpy as np

import packed
from leaf import geometry
from local import Local
from packed import Packed
from tissue import Model, lam


def check_trajectory(M, w, p, U):
    T = M.T
    plan = Packed(M, w)
    base = Local(M, w)
    L = np.ascontiguousarray(M.G.transpose(1, 0, 2).reshape(-1, T.shape[1]))
    Lw = np.ascontiguousarray(
        (M.G * M.weights[:, None, None]).transpose(1, 0, 2).reshape(L.shape)
    )
    rec = []
    inv = np.linalg.pinv(T).T
    for i, v in enumerate(U):
        q = v.reshape(M.nc, -1) @ inv
        args = q, L, Lw, p * ((i + 1) / 6), M.H, M.g, lam
        _, _, _, f = base.force(*args)
        residual = float(
            abs(np.bincount(M.ids.ravel(), f.ravel(), minlength=M.nd)[M.free]).max()
        )
        vals = []
        original = packed.native
        try:
            for fn in (original, None):
                packed.native = fn
                vals.append(float(np.max(abs(plan.force(*args)[-1] - f))))
        finally:
            packed.native = original
        assert residual < 1.0e-9 and max(vals) < 1.0e-11
        rec.append(
            dict(
                load_step=i + 1,
                residual=residual,
                packed_force_diff=vals[0],
                numpy_force_diff=vals[1],
            )
        )
    return rec


def check():
    mask, p, _ = geometry()
    w = np.load("density_rules.npz")["adaptive"]
    T = np.load("rotation_basis.npz")["T"]
    M = Model(len(mask), T, 6, mask)
    with np.load("speed_fields.npz") as fields:
        rec = check_trajectory(M, w, p, fields["U"])
    print(rec[-1], flush=True)
    Path("packed_checks.json").write_text(json.dumps(rec, indent=2) + "\n")


if __name__ == "__main__":
    check()
