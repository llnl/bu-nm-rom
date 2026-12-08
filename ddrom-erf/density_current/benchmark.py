"""Benchmark the native variants with one warm-up and seven timed runs each."""

import json
import platform
from statistics import median
import numpy as np
import density as d
from density import here
from single import run, setup


def main():
    ref = np.load(here / "full.npy", mmap_mode="r")
    cases = {
        "single_dd": lambda: run(0, nz=128, tol=1e-6),
        "single_dense_full": lambda: run(0, nz=128, tol=-1, rank=0),
        "matched_active_full": lambda: run(0, rank=0),
        "matched_unsampled_dd": lambda: run(0),
        "sampled_dd": lambda: run(),
        "accurate_sampled_dd": lambda: run(steps=4),
    }
    data = {name: {"times": []} for name in cases}
    for i in range(8):
        for name in np.random.default_rng(101 + i).permutation(list(cases)):
            u, sec, c = cases[name]()
            if i == 0:
                del u
                continue
            item = data[name]
            item["times"].append(sec)
            item["median_s"] = median(item["times"])
            if i == 1:
                m = d.compare(ref, u.astype(float, copy=False))
                item.update(m)
                active, dense = c.mean(1, dtype=float)
                item.update(
                    mean_active=active,
                    mean_dense=dense,
                    cell_fraction=(dense + (active - dense) / 4) / active,
                )
                if name == "sampled_dd":
                    np.save(here / "prediction.npy", u)
                    assert (
                        m["max_error"] < 0.00065 and m["anomaly_integral_drift"] < 1e-6
                    )
                if name == "accurate_sampled_dd":
                    assert m["max_error"] < 0.00045
            del u
        print("round", i, flush=True)
    # Trace outside benchmark timing and check it matches the measured solution.
    u, _, counts, mask = run(trace=True)
    np.testing.assert_array_equal(u, np.load(here / "prediction.npy"))
    np.testing.assert_array_equal((mask == 64).sum((1, 2)), counts[1])
    np.testing.assert_array_equal((mask != 0).sum((1, 2)), counts[0])
    np.save(here / "mask.npy", mask)
    out = dict(
        results=data, sites=setup(48, 16, 10)[1].tolist(), platform=platform.platform()
    )
    (here / "results.json").write_text(json.dumps(out, indent=2))
    for name, m in data.items():
        print(
            name,
            m["median_s"],
            m["relative_error"],
            m["max_error"],
            m["anomaly_integral_drift"],
            m["cell_fraction"],
        )


if __name__ == "__main__":
    main()
