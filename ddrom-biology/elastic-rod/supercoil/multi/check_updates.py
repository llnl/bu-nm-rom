"""Compare Newton updates away from equilibrium, including growing and shrinking contact sets."""

import json
from pathlib import Path
import numpy as np
from run import TURNS
from symmetric import evaluate, start
from multi import RADIUS, STIFF
from native import setup, setup_fused, setup_packed


def check(key):
    red = key == "sampled"
    reference, _ = start(red)
    packed, _ = start(red)
    for model in (reference, packed):
        setup(model, True, red)
    setup_fused(reference)
    setup_packed(packed)
    rng = np.random.default_rng(23)
    with np.load(key + ".npz") as states:
        q = states["q"][:, : packed.nd]
    errors = []
    for turn in (1.0, 1.60, 2.0, 1.45, 1.1, 1.9, 1.5):
        state = q[np.flatnonzero(TURNS == turn)[0]].copy()
        noise = rng.standard_normal(packed.nd) * 1e-7
        noise[packed.fixed] = 0
        a = evaluate(reference, state + noise)
        b = evaluate(packed, state + noise)
        # The old nonconverged evaluation returns mirror-weighted forces.
        # Reconstruct unweighted forces for the complete pair list instead.
        assert np.array_equal(a[1], b[1])
        i, j = a[1].T
        forces = STIFF * (RADIUS - np.linalg.norm(a[0][i] - a[0][j], axis=1)) ** 2
        assert np.allclose(forces, b[2], atol=1e-11, rtol=1e-10)
        assert abs(a[3] - b[3]) < 1e-9 and abs(a[4] - b[4]) < 1e-9
        delta = np.linalg.norm(a[5] - b[5]) / np.linalg.norm(a[5])
        errors.append(float(delta))
    assert max(errors) < 1e-5
    return dict(cases=len(errors), max_relative_increment_difference=max(errors))


if __name__ == "__main__":
    result = {k: check(k) for k in ("full", "sampled")}
    print(result)
    Path("updates.json").write_text(json.dumps(result, indent=2) + "\n")
