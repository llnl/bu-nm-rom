# Hydrodynamics with DD-FEM

The [1D Sod shock tube](shock-tube/README.md) demonstrates local POD training and conservative assembly for compressible gas dynamics. A basis trained on short tubes is reused across a longer tube. The example compares the reduced prediction with full discontinuous Galerkin and the exact Riemann solution.

[Watch the waves evolve](shock-tube/results/sod.gif) · [Watch local training and global assembly](shock-tube/results/local-to-global.gif) · [View all 16 training runs](shock-tube/results/training-cases.png) · [Inspect the measurements](shock-tube/results/benchmark.json)

The [2D four-quadrant Riemann problem](four-quadrant/README.md) tests whether elements trained on small, rotated shocks and local shock interactions transfer to a held-out four-shock configuration. It compares full DG, POD and shallow sparse autoencoders under identical time steps and a coarser reduced time step.

[Watch the local training](four-quadrant/results/local-training.gif) · [Watch the global solutions](four-quadrant/results/global-comparison.gif) · [Inspect autoencoder convergence](four-quadrant/results/training-convergence.png)

The default 2D solver uses the revised 64-case decoder. The training-set comparison measures how additional local data and directionally limited reconstruction affect ringing at the shock junction. [Watch the comparison](four-quadrant/results/ringing-comparison.gif) · [See the accuracy and speed measurements](four-quadrant/README.md#reducing-ringing-at-the-shock-interaction)
