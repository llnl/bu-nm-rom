import numpy as np
import density as d
from density import here
from single import run, setup
from prepare import operators

v, idx, proj = setup(48, 16, 10)
assert len(set(idx)) == 16 and idx.min() >= 0 and idx.max() < 64
assert np.isfinite(proj).all()
# Sampling every cell with all 64 collateral modes recovers Galerkin.
allidx, full = operators(np.load(here / "gram.npy"), v, 64, 64)
np.testing.assert_allclose(full, v, atol=1e-12)
for kwargs in [dict(ns=65), dict(dim=17), dict(nz=129), dict(rank=65), dict(steps=0)]:
    try:
        run(**kwargs)
    except ValueError:
        continue
    raise AssertionError(kwargs)
u, _, counts = run()
assert np.all(counts[0] >= counts[1]) and (counts[0] <= 1024).all()
assert (counts[0] > counts[1]).any()
ref = np.load(here / "full.npy", mmap_mode="r")
m = d.compare(ref, u.astype(float))
assert m["max_error"] < 0.00065 and m["anomaly_integral_drift"] < 1e-6
assert abs(m["full_front_m"] - m["reduced_front_m"]) < 1
print(
    "Checked sampling operator, dimensions, patch counts and 181 reference outputs.", m
)
