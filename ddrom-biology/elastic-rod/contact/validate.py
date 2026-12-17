"""Independent all-block broad phase, followed by edge and interior segment minima."""

import hashlib
import json
from pathlib import Path

import numpy as np

from contact import gradient
from cycle import PEAK
from rod import DS, centerline
from setup_rod import D, model


def dot(u, v):
    return np.einsum("ij,ij->i", u, v)


def distance(x, cut=256, cap=np.inf):
    # A node pair one turn apart supplies a conservative upper bound.
    best = min(cap, np.linalg.norm(x[512:] - x[:-512], axis=1).min()) + 1.0e-12
    size = 64
    i, j = np.triu_indices((len(x) - 1) // size, 1)
    while True:
        blocks = np.lib.stride_tricks.sliding_window_view(x, size + 1, axis=0)[::size]
        low, high = blocks.min(2), blocks.max(2)
        gap = np.maximum(0, np.maximum(low[i] - high[j], low[j] - high[i]))
        keep = (dot(gap, gap) <= best**2) & ((j - i + 1) * size - 1 >= cut)
        i, j = i[keep], j[keep]
        if len(i) == 0:
            return best
        r = x[size * i] - x[size * j]
        valid = (j - i) * size >= cut
        if valid.any():
            best = min(best, np.sqrt(dot(r, r)[valid].min()) + 1.0e-12)
        if size == 1:
            break
        i = (2 * i[:, None] + [0, 1, 0, 1]).ravel()
        j = (2 * j[:, None] + [0, 0, 1, 1]).ravel()
        size //= 2
    u = x[i + 1] - x[i]
    v = x[j + 1] - x[j]
    r = x[i] - x[j]
    uu, vv = dot(u, u), dot(v, v)
    for sign in (0, 1):
        for y, e, ee in ((r + sign * u, v, vv), (-r + sign * v, u, uu)):
            diff = y - (dot(y, e) / ee).clip(0, 1)[:, None] * e
            best = min(best, np.sqrt(dot(diff, diff).min()))
    cross = np.cross(u, v)
    det = dot(cross, cross)
    s = dot(np.cross(-r, v), cross)
    t = dot(np.cross(-r, u), cross)
    ok = (det > 0) & (s > 0) & (s < det) & (t > 0) & (t < det)
    if ok.any():
        best = min(best, np.min(abs(dot(r, cross)[ok]) / np.sqrt(det[ok])))
    return float(best)


def check_retrained(orig, frozen):
    """Check the POD space and quadrature independently of SVD conventions."""
    basis, reference = orig["basis"], frozen["basis"]
    np.testing.assert_equal(basis.shape, reference.shape)
    # Singular vectors can flip signs or rotate within a repeated singular space.
    # Check orthonormality as well as containment to reject missing/scaled modes.
    np.testing.assert_allclose(
        basis.T @ basis, np.eye(basis.shape[1]), atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        reference @ (reference.T @ basis), basis, atol=1e-10, rtol=0, equal_nan=False
    )
    np.testing.assert_array_equal(orig["ids"], frozen["ids"])
    weights = orig["weights"]
    np.testing.assert_equal(weights.shape, frozen["weights"].shape)
    np.testing.assert_allclose(weights, frozen["weights"], atol=1e-12, rtol=1e-12)


def main():
    data = np.load("cycle.npz")
    stats = json.loads(Path("cycle.json").read_text())
    frozen = np.load("frozen.npz")
    if Path("../rod_fields.npz").exists():
        with np.load("../rod_fields.npz") as orig:
            check_retrained(orig, frozen)
    assert (
        hashlib.sha256(frozen["basis"].tobytes()).hexdigest()
        == "fc685bdf9b232969b01f65d1c651f77dc699f6668911c9d0a5beb44c37f43dd2"
    )
    assert stats["full"]["active"] == stats["sampled"]["active"]
    results = {}
    for key in ["full", "sampled", "free"]:
        states = data[key]
        np.testing.assert_allclose(
            np.linalg.norm(np.diff(states, axis=1), axis=2), DS, atol=1.0e-12, rtol=0
        )
        distances = []
        for step, x in enumerate(states):
            d = distance(x)
            distances.append(d)
            if key != "free":
                assert distance(x, 128, D + 1.0e-7) >= D - 1.0e-9
                rec = stats[key]["steps"][step]
                assert rec["residual"] < 1.0e-9 and rec["reaction"] >= 0
                assert d >= D - 1.0e-9 and abs((d - D) * rec["reaction"]) < 1.0e-8
        assert np.max(abs(states[-1] - data["rest"])) < 1.0e-8
        results[key] = distances
        print(key, min(distances), distances[PEAK], flush=True)
    assert results["free"][PEAK] < D
    # Independently reconstruct peak constrained equilibrium in each test space.
    for k in ["full", "sampled"]:
        m = model(k == "sampled")
        m.drive = m.target
        a = data[k + "_peak"]
        v = a - m.rest
        if m.reduced:
            u = v.reshape(-1, 3)
            q = np.zeros(m.nd)
            q[m.ids[:, :3]] = u[:-1:64]
            q[-3:] = u[-1]
            b = u[:-1].reshape(m.np, 64, 3)[:, 1:] - (m.A[1:-1] @ q[m.ids].T).transpose(
                2, 0, 1
            )
            q[m.ids[:, 3:-3]] = b.reshape(m.np, -1) @ frozen["basis"]
        else:
            q = v.ravel()
        np.testing.assert_allclose(m.recover(q), a, atol=1.0e-11, rtol=0)
        rec = stats[k]["steps"][PEAK]
        loc = np.array(rec["closest"])

        def sep(q):
            x = centerline(m.recover(q))
            j = loc.astype(int)
            y = x[j] + (loc - j)[:, None] * (x[j + 1] - x[j])
            return y[1] - y[0]

        n = sep(q) / np.linalg.norm(sep(q))
        g = gradient(m, a, loc, n)
        dq = np.random.default_rng(42).normal(size=m.nd)
        h = 1.0e-5
        fd = (np.linalg.norm(sep(q + h * dq)) - np.linalg.norm(sep(q - h * dq))) / (
            2 * h
        )
        assert abs(fd - g @ dq) < 1.0e-8
        _, R, _ = m.assemble(q, np.zeros((len(m.w), 3)), np.zeros(3))
        results[k + "_balance"] = float(np.max(abs((R - rec["reaction"] * g)[3:])))
        assert results[k + "_balance"] < 1.0e-8
    Path("separations.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
