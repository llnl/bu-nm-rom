"""Compare the packed updates with the previous compiled solvers."""

from pathlib import Path
import json
import numpy as np
from run import TURNS
from symmetric import start, jacobian, M, SIGN
from rod import centerline
from multi import pairs
from branch import inv
import native


def check_derivative(key, states):
    m, _ = start(key == "sampled")
    native.setup(m, True, False)
    rng = np.random.default_rng(42)
    errors = []
    for turn in (1.0, 1.6, 2.0):
        k = np.flatnonzero(TURNS == turn)[0]
        q = states["q"][k, : m.nd]
        p = pairs(states["x"][k])
        i, j = p[:, 0], 2 * M - p[:, 1]
        w = rng.normal(size=m.nd)
        w[m.fixed] = 0
        w /= np.linalg.norm(w)

        def chords(u):
            x = centerline(m.recover(u))
            return (x[-1] - x[i]) + (x[-1] - x[j]) * SIGN

        eps = 1.0e-5
        fd = (chords(q + eps * w) - chords(q - eps * w)) / (2 * eps)
        exact = jacobian(m, m.recover(q), i, j) @ w
        errors.append(float(np.max(abs(fd - exact))))
    assert max(errors) < 1e-8
    return max(errors)


def check_condensation():
    """Compare batched elimination with an independent pivoted band solve."""
    m, _ = start(True)
    native.setup(m, False, True)
    rng = np.random.default_rng(31)
    blocks = rng.normal(size=(32, 18, 18))
    blocks = blocks @ blocks.transpose(0, 2, 1) + np.eye(18)
    i, j = m.ij
    K = np.bincount(
        m.band.ravel(), blocks[:, i, j].ravel(), minlength=m.width * m.nd
    ).reshape(m.width, -1)
    worst = 0.0
    for n in (1, 33, 226):
        b = rng.normal(size=(m.nd, n))
        x = native.solve(m, K, b)
        y = inv(m, K.copy(), b.copy())
        worst = max(worst, float(np.max(abs(x - y))))
    assert worst < 1e-10 and m.fallbacks == 0
    # A zero local pivot with nonzero coupling requires the pivoted fallback.
    K[0, 3] = 0
    x = native.solve(m, K.copy(), b.copy())
    assert m.fallbacks == 1 and np.allclose(x, inv(m, K.copy(), b.copy()))
    return dict(max_abs_error=worst, pivot_fallback_passed=True)


def check_fused(key, states):
    """Compare every contact identity and the assembled tangent at saved states."""
    from multi import STRIDE, RADIUS

    m, _ = start(key == "sampled")
    native.setup(m, True, m.reduced)
    native.setup_fused(m)
    worst_r = worst_K = 0.0
    for q, x in zip(states["q"], states["x"], strict=True):
        q = q[: m.nd]
        y = m.recover(q)
        x2, p = native.geometry(m, y, STRIDE, RADIUS)
        assert np.max(abs(x - x2)) < 1.0e-11
        assert set(map(tuple, p)) == set(map(tuple, pairs(x)))
        # Smooth, nonconstant test loads also exercise transverse tangent terms.
        loads = np.ascontiguousarray(0.3 * x[: M + 1] + m.force[0])
        forces = loads[m.indices]
        if m.reduced:
            _, r, K = m.assemble(q, m.force, np.zeros(3), forces)
        else:
            _, r, K = m.assemble(q, forces, np.zeros(3))
        r2, K2 = native.assemble(m, q, loads)
        worst_r = max(worst_r, float(np.max(abs(r - r2))))
        worst_K = max(worst_K, float(np.max(abs(K - K2))))
    assert worst_r < 1e-9 and worst_K < 1e-8
    return dict(
        contact_sets_checked=len(TURNS),
        max_residual_difference=worst_r,
        max_tangent_difference=worst_K,
    )


def main():
    times = json.loads(Path("timing.json").read_text())
    stats = {}
    for key in ("full", "sampled"):
        old = "fused_" + key
        with np.load(old + ".npz") as a, np.load(key + ".npz") as b:
            assert len(a["q"]) == len(b["q"]) == len(TURNS)
            assert np.array_equal(a["pairs"], b["pairs"])
            for x1, x2 in zip(a["x"], b["x"], strict=True):
                assert set(map(tuple, pairs(x1))) == set(map(tuple, pairs(x2)))
            changes = {
                name: float(np.max(abs(a[name] - b[name])))
                for name in ("x", "torque", "reaction")
            }
            assert (
                changes["x"] < 1e-7
                and changes["torque"] < 1e-7
                and changes["reaction"] < 1e-6
            )
            stats[key] = dict(
                fused_checks=check_fused(key, b),
                max_absolute_change=changes,
                max_chord_derivative_error=check_derivative(key, b),
                speedup_over_previous=np.median(times[old]) / np.median(times[key]),
            )
    stats["condensation_tests"] = check_condensation()
    stats["median_seconds"] = {
        key: float(np.median(values)) for key, values in times.items()
    }
    stats["matched_speedup"] = np.median(times["full"]) / np.median(times["sampled"])
    print(stats)
    Path("comparison.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
