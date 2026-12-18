# Magnetohydrodynamics examples

## Orszag–Tang vortex arrays

[Example and reproduction instructions](orszag-tang/README.md) · [Pareto curves](orszag-tang/figures/pareto.png)

The [Orszag–Tang example](orszag-tang/) compares two intrusive solvers,
POD-DDFEM and autoencoder DDFEM, with coarse Athena++. Both transfer local
models trained on 1×1 and 3×3 domains to a 6×6 array without retraining.

The example includes a [domain-decomposed residual](orszag-tang/ddom_ot.py),
its [Jacobian](orszag-tang/ot_jacobian.py) and
[C++ sampling of HLLD fluxes and constrained transport](orszag-tang/transfer_sampling.cpp).
The [regression tests](../tests/test_ot_transfer.py) use small synthetic
models and run without the benchmark trajectories.
