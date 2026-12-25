# Hydrodynamics with DD-FEM

The [1D Sod shock tube](shock-tube/README.md) compares full DG, POD DD-FEM and autoencoder DD-FEM against the exact Riemann solution. The animation uses 3,072 unknowns and 1,440 steps for both reduced models. The autoencoder gives 88% less density ringing at the contact and 81% less at the shock in this comparison. The Pareto study measures the fastest runs at a 0.30% mean error against the analytic solution, where coarse DG, POD and autoencoder reach 9.98×, 10.62× and 19.68× speedup over fine DG, respectively. Against the fine DG trajectory at the same error target, the corresponding speedups are 18.81×, 22.09× and 12.16×.

In the 64-element follow-up the autoencoder beat all 48 fine-DG and 73 analytic coarse-front points on final error and median runtime.

[Watch the waves evolve](shock-tube/results/sod.gif) · [Compare the autoencoder with 64-element DG(1)](shock-tube/README.md#64-element-dg1-comparison) · [Read the historical Pareto fronts](shock-tube/README.md#speed-versus-accuracy) · [Check recovery and the follow-up sweep](shock-tube/README.md#recovery-of-the-native-dg-update) · [See how the local elements are trained](shock-tube/README.md#from-local-training-to-the-global-solve) · [Explore element size and latent dimension](shock-tube/STUDIES.md)

The [2D four-quadrant Riemann problem](four-quadrant/README.md) tests whether elements trained on small, rotated shocks and local shock interactions transfer to a held-out four-shock configuration. It compares full DG, POD and shallow sparse autoencoders under identical time steps and a coarser reduced time step. [Two-rate POD/DG and coarse DG on eight shocks](four-quadrant/README.md#two-rate-poddg-dd-fem-against-coarse-dg) · [Eight-shock Pareto gate](four-quadrant/README.md#eight-shock-pareto-gate).

[Watch the local training](four-quadrant/results/local-training.gif) · [Watch 512² DG, 384² DG and 456² POD/DG](four-quadrant/results/two-rate-dg-comparison.gif) · [Inspect autoencoder convergence](four-quadrant/results/training-convergence.png)

The default 2D solver uses the revised 64-case decoder. The training-set comparison measures how additional local data and directionally limited reconstruction affect ringing at the shock junction. [Watch the comparison](four-quadrant/results/ringing-comparison.gif) · [See the accuracy and speed measurements](four-quadrant/README.md#reducing-ringing-at-the-shock-interaction)

The [periodic Kelvin–Helmholtz problem](kelvin-helmholtz/README.md) uses Taylor–Hood finite elements for viscous incompressible shear-layer flow. It transfers frozen local POD and autoencoder models to horizontally extended `1 × 4` and `1 × 8` domains. [See local training and global assembly](kelvin-helmholtz/README.md#from-local-training-to-the-global-solve) · [Compare accuracy and speed](kelvin-helmholtz/README.md#accuracy-and-speed)

The [miscible Rayleigh–Taylor problem](rayleigh-taylor/README.md) transfers learned tiles from independent unit-square donors to a `1 × 4` Boussinesq flow through `t = 6`. The study compares POD DD-FEM, autoencoder DD-FEM, and coarse Taylor–Hood FEM against the same fine FEM trajectory. [See local training and global assembly](rayleigh-taylor/README.md#from-local-training-to-the-global-solve) · [Compare accuracy and speed](rayleigh-taylor/README.md#accuracy-and-speed)
