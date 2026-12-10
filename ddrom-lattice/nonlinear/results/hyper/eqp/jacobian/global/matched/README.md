# Matched full FEM and DD-FEM benchmark

**DD-FEM ran 4.31× faster than optimized full FEM on 1,000 cells.**
The [earlier 9.78× result](../README.md) used the original full FEM
solver. The matched comparison is the appropriate figure for reporting
the advantage of DD-FEM when both solvers have the same optimizations.

![Matched timing and accuracy on two loads](matched.png)

## Timings and errors

Times are medians of four fresh builds and solves per method, alternating
which method runs first. Speedup is the ratio of unrounded median times.
Errors are relative to the optimized full FEM solution at 8% nominal compression.

| Cells and load | Full FEM | DD-FEM | Speedup | Displacement | Reaction | Energy |
|---|---:|---:|---:|---:|---:|---:|
| 64 | 0.1946 s | 0.0731 s | 2.66× | 0.15763% | 0.02556% | 0.03050% |
| 216 | 0.7912 s | 0.2256 s | 3.51× | 0.12144% | 0.01161% | 0.03302% |
| 1,000 | 5.2881 s | 1.2280 s | **4.31×** | 0.14581% | 0.00859% | 0.04267% |
| 1,000 shifted | 5.2915 s | 1.2360 s | **4.28×** | 0.36784% | 0.01647% | 0.05588% |

On the original 1,000-cell test the full solver took 91 nonlinear iterations
and DD-FEM took 81. Full FEM times ranged from 5.216 to 5.404 s and DD-FEM
times from 1.206 to 1.248 s. With setup excluded, median solve times were
4.079 and 0.948 s, respectively. Peak relative displacement error across
the eight steps was 0.17413% on the original load and 0.36784% on the
shifted load. The second load moves the center from (0.72, 0.38) to
(0.35, 0.64) without changing the basis or quadrature rule.

## What the comparison controls

Both solvers share the seven-state predictor, recycled L-BFGS (20 pairs
retained and 28 maximum), geometric nested dissection, single-precision
Cholesky trace preconditioning and double-precision equilibrium checks.
Both use the same material, mesh, boundary conditions, eight load steps,
line search and relative residual tolerance of 1e-8. Every measured run
used the mixed-precision backend without a restart.

Full FEM eliminates cell interiors only when applying the reference
stiffness inverse. It projects interior forces onto the cell faces with
the transpose of the harmonic lift, solves the assembled face system,
and recovers the interior response including the local force contribution.
The nonlinear residual still uses all 330,297 free nodal coordinates and
448 Gauss points per cell on the largest specimen. DD-FEM uses 75,897
free coordinates and the same 178-point rule learned previously. The
respective trace systems have 87,297 and 43,897 free coordinates.

Timings include assembly, factorization, nonlinear solves and recovery of
all nodal fields. Shared cell and geometry construction, compilation,
offline training, file I/O and validation are excluded. Results are local
to macOS with Accelerate. Other platforms use double-precision factors.

## Verification

The condensed double-precision inverse was checked against the assembled
full stiffness on three random right-hand sides. Over 32 load states, the
largest relative displacement difference between optimized full FEM and
the original double-precision full FEM was 2.74 × 10⁻⁷ or less.
The checks recompute the full nodal residual and verify boundary values,
reaction balance, energy and positive deformation determinants. An
independent nodal implementation checks DD-FEM and reintegrates its
states at all Gauss points.

[Raw measurements](benchmark.json) · [DD-FEM reintegration](audit.json) ·
[Full solver](../../../../../../fast_full.py) · [Shared solver code](../../../../../../fast_global.py)

## Reproduce

From ddrom-lattice use the [nonlinear dependencies](../../../../../../README.md#reproduce)
and the [frozen basis and weights](../../rules.npz). The scripts replace the
results in this directory. The original double FEM reference is loaded
from the parent benchmark or recomputed outside the timed section.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python nonlinear/run_matched.py
python nonlinear/check_matched.py
python nonlinear/plot_matched.py
```

Use `--cells 4 --repeats 1` on the first command for a short check.
