# Faster global solves for the nonlinear lattice

The [matched comparison](matched/README.md) gives **4.31×** against optimized full FEM. The timings below use the original full FEM baseline.

On 1,000 cells, the optimized solver took **1.226 s** for setup and all
eight equilibria. That is **1.92× faster than the previous 178-point solver**
and **9.78× faster than the existing full FEM implementation**. The
largest relative change in the displacement field from the previous
DD-FEM solver was 2.32 × 10⁻⁷ or less across both loads and all sizes.

![Runtime, nonlinear iterations and displacement error](performance.png)

## Measured performance

| Cells and load | Full FEM | Previous | Recycled | Optimized | Gain vs previous | Speedup vs FEM | Iterations, previous → optimized |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.2903 s | 0.1033 s | 0.0789 s | 0.0711 s | 1.45× | 4.08× | 105 → 62 |
| 216 | 1.3482 s | 0.3680 s | 0.2751 s | 0.2210 s | 1.67× | 6.10× | 114 → 70 |
| 1,000 | 11.9960 s | 2.3598 s | 1.7920 s | 1.2264 s | 1.92× | 9.78× | 124 → 81 |
| 1,000 shifted | 11.7583 s | 2.3406 s | 1.7725 s | 1.2046 s | 1.94× | 9.76× | 120 → 78 |

The original load uses medians of three fresh runs in rotating order.
Optimized times ranged from 1.220 to 1.243 s on the largest lattice.
The shifted load is a single transfer check. Timings include assembly,
factorization, all load steps and full-field reconstruction. They exclude
shared geometry construction, compilation, offline training and file I/O.
Full FEM uses the existing double-precision solver with its original
continuation strategy. The 9.78× comparison includes both model reduction
and solver improvements.

## Accuracy on 1,000 cells

All errors are relative to a fresh nonlinear FEM run. Peak displacement
covers all eight loads. Other errors use the last step.

| Load and solver | Displacement | Peak displacement | Reaction | Energy |
|---|---:|---:|---:|---:|
| Original, previous | 0.145806% | 0.174125% | 0.008592% | 0.042672% |
| Original, optimized | 0.145809% | 0.174126% | 0.008592% | 0.042672% |
| Shifted, previous | 0.367847% | 0.367847% | 0.016470% | 0.055883% |
| Shifted, optimized | 0.367831% | 0.367831% | 0.016470% | 0.055883% |

All 96 reduced states passed independent nodal checks of boundary conditions,
reaction balance, energy and sampled equilibrium. Reintegration at all 448
points found positive deformation determinants throughout. The smallest
determinant exceeded 0.773. No optimized benchmark run needed a restart.

## Algorithm

All reduced runs use the same [178-point Jacobian-matched rule](../README.md),
13 face modes, 32 interior modes, displacement boundary conditions and
eight increments through 8% nominal compression. The preconditioner
comes from the undeformed stiffness. Harmonic lifting decouples its
interior block, so each cell still applies its own small dense inverse.

1. **Previous** uses the original double-precision sparse trace factor,
   an elastic predictor and a fresh ten-pair L-BFGS history at each step.
2. **Recycled** extrapolates from up to seven converged states on a uniform
   strain grid, including the initial zero state. It keeps up to 20
   positive-curvature secant pairs between loads and 28 within a step.
   Changing the load increment clears the history and resets the predictor.
   The trace factor stays in double precision.
3. **Optimized** also partitions the lattice along its longest axis,
   eliminates the two subdomains before their shared faces, and repeats
   recursively. A single-precision sparse Cholesky factor uses this ordering
   on macOS. The solver converts each result back to double precision.
   Displacements, local bubble solves, gradients, stresses, L-BFGS updates,
   line search, reaction and residual checks use double precision.

The equilibrium tolerance remains 1e-8 relative to the reaction. Failed
single-precision factorization uses the double factor. If nonlinear
convergence fails, the optimized solver restarts the path with the original
double-precision method. On other platforms the recycled solver uses the
existing double-precision backend. The reported mixed-precision timings
apply to the Apple Accelerate implementation.

## Reproduce

Run from ddrom-lattice with the [nonlinear dependencies](../../../../../README.md#reproduce),
a C compiler and the [archived weights](../rules.npz). No refit is needed.
These commands replace the benchmark, fields, audit and plot in this folder.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python nonlinear/run_global.py
python nonlinear/check_global.py
python nonlinear/plot_global.py
```

For a quick run use `--cells 4 --repeats 1` on the first command.
The audit also exercises unequal increments, unloading and an injected
failure to check the double-precision restart.

[Solver](../../../../../fast_global.py) · [Benchmark](benchmark.json) ·
[Independent checks](audit.json)
