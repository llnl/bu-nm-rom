"""Verify the optimized time integrator and frozen-basis wall trajectories."""

import json
from math import factorial
import re

from wall import contact, digest, out, rise
from single import run
import numpy as np
from density import here


def check_tableau():
    # For a fixed patch set and sampling plan the RHS is at most quadratic.
    # Only rooted trees with zero, one or two children can contribute.
    text = (here / "single.cpp").read_text().split("A[9][9]=")[1].split(";")[0]
    rows = re.findall(r"\{([^{}]+)\}", text)
    assert len(rows) == 9
    a = np.zeros((10, 10))
    for j, row in enumerate(rows, 1):
        a[j, :j] = np.fromstring(row.replace("f", ""), sep=",", dtype=np.float32)
    weights = {1: [(a.sum(axis=1), 1)]}
    for n in range(2, 6):
        weights[n] = [(a @ v, n * g) for v, g in weights[n - 1]]
        for left in range(1, (n - 1) // 2 + 1):
            for u, f in weights[left]:
                for v, g in weights[n - 1 - left]:
                    weights[n].append((a @ (u * v), n * f * g))
    for trees in weights.values():
        for v, g in trees:
            np.testing.assert_allclose(v[-1] * g, 1.0, rtol=2e-6)
    # Linear stability polynomial is the exponential truncated at degree 9.
    v = np.ones(10)
    for j in range(1, 10):
        v = a @ v
        np.testing.assert_allclose(v[-1] * factorial(j), 1.0, rtol=2e-6)


def main():
    check_tableau()
    dest = out / "optimized"
    data = json.loads((dest / "wall.json").read_text())
    assert data["method"] == "rk9"
    for name, sha in data["sha256"].items():
        assert digest(here / name) == sha
    for test in data["tests"]:
        n = test["nx"]
        ref = np.load(out / f"ref{n}.npy", mmap_mode="r")
        rom, _, counts, mask = run(
            nx=n, end=test["end_s"], method="rk9", steps=1, trace=True
        )
        np.testing.assert_array_equal(rom, np.load(dest / f"rom{n}.npy", mmap_mode="r"))
        np.testing.assert_array_equal(counts[0], (mask > 0).sum((1, 2)))
        np.testing.assert_array_equal(counts[1], (mask == 64).sum((1, 2)))
        assert set(np.unique(mask)) == {0, 16, 64}
        hit = contact(ref)
        assert contact(rom) == hit and rise(rom)[-1] == rise(ref)[-1]
        # Recompute errors independently, using one frame at a time.
        for a, b, key in [
            (ref, rom, "peak_pct"),
            (ref[hit:, :, -16:], rom[hit:, :, -16:], "wall_strip_peak_pct"),
        ]:
            error = max(
                np.sqrt(np.sum((x - y) ** 2) / np.sum(x**2)) for x, y in zip(a, b)
            )
            np.testing.assert_allclose(100 * error, test["ddfem"][key], rtol=1e-9)
        print(
            n,
            "columns: verified impact, wall height, sampled patches, errors and all frames.",
        )


if __name__ == "__main__":
    main()
