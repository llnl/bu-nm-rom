# Empirical quadrature for nonlinear lattice compression

This study compares four ways to select or weight Gauss points for the
same hyper-reduced DD-FEM solver. All use the same 13 face modes, 32
interior modes, condensed preconditioner, nonlinear correction, displacement
profile, eight load increments and 1e-8 sampled equilibrium tolerance.
The original greedy example and its files remain unchanged.

![Error curves and timing distributions](comparison.png)

[Weights and bases](rules.npz) · [Training diagnostics](training.json) ·
[Screening results](screening.json) · [Five-run results](benchmark.json) ·
[Independent checks](audit.json)

## Measurements

The 204-point libROM rule improved final displacement and reaction
accuracy at all three sizes. The hybrid had the smallest worst-step
displacement error on the largest specimen. The 214-point standalone LP
missed the baseline accuracy. The 204-point runs and the greedy runs
overlap in time, so this comparison does not establish a speed advantage.

| Cells | Method | Time | Speedup vs FEM | Final displacement | Peak displacement | Final reaction | Final energy |
|---|---|---:|---:|---:|---:|---:|---:|
| 64 | Greedy NNLS | 0.111 s | 2.58× | 0.1957% | 0.1957% | 0.0383% | 0.0386% |
| 64 | libROM EQP | 0.114 s | 2.53× | 0.1500% | 0.1500% | 0.0261% | 0.0307% |
| 64 | LP-EQP | 0.116 s | 2.48× | 0.7154% | 0.7154% | 0.0959% | 0.0667% |
| 64 | libROM + LP | 0.113 s | 2.55× | 0.1546% | 0.1546% | 0.0303% | 0.0354% |
| 216 | Greedy NNLS | 0.384 s | 3.60× | 0.1364% | 0.1380% | 0.0242% | 0.0383% |
| 216 | libROM EQP | 0.383 s | 3.62× | 0.1052% | 0.1606% | 0.0117% | 0.0308% |
| 216 | LP-EQP | 0.386 s | 3.58× | 0.5879% | 0.5879% | 0.0694% | 0.0677% |
| 216 | libROM + LP | 0.388 s | 3.57× | 0.1059% | 0.1550% | 0.0154% | 0.0348% |
| 1,000 | Greedy NNLS | 2.461 s | 4.88× | 0.1650% | 0.2023% | 0.0220% | 0.0488% |
| 1,000 | libROM EQP | 2.457 s | 4.89× | 0.1494% | 0.2002% | 0.0087% | 0.0402% |
| 1,000 | LP-EQP | 2.491 s | 4.82× | 0.5087% | 0.5087% | 0.0614% | 0.0754% |
| 1,000 | libROM + LP | 2.465 s | 4.87× | 0.1459% | 0.1948% | 0.0118% | 0.0431% |

All errors use full FEM at the same step as the reference. Peak refers
to the maximum relative displacement error across eight steps. Energy
is the value returned by the sampled potential. The independent audit
also reintegrates the saved fields at every quadrature point. The full
FEM medians were 0.288, 1.384 and 12.012 seconds, respectively. Five runs
per size rotated solver order. Setup, factorization, the complete ramp
and field reconstruction are timed. Geometry construction, compilation,
training, I/O and validation are excluded.

All 96 reduced equilibria passed independent checks on boundary values,
balance of vertical reactions, agreement of nodal and direct-gradient
kernels and positive determinants at every Gauss point. The sampled
relative residual was below 1e-8. The all-point projected residual is
larger because the computed states solve the sampled equations.

The original basis and greedy weights were reused. With the common
training matrix already available, the single-rank libROM driver took
5.30 s including MPI startup and binary input. Standalone LP fitting took
4.68 s in memory. Hybrid reweighting took another 0.034 s. These are
single observations of different offline stages, separate from the
repeated online timings.


## How each rule is constructed

All 448 candidate Gauss points have the same original volume weight. The
unknowns are nonnegative multipliers on those weights. A contains the
projected nonlinear force corrections of 432 local states from eight-cell
snapshots and their rigid tilts. Each state contributes 138 rows normalized
by the norm of its integrated correction. The linear stiffness stays exact.
Training uses no large-domain fields. We examined the three test sizes
when choosing the settings, so they are tuning benchmarks. An independent
load family is still needed to establish generalization.

- **Greedy NNLS** uses the frozen 207-point baseline with a 0.910% aggregate
  relative training residual.
- **libROM EQP** calls the actual [CAROM NNLS solver](https://github.com/LLNL/libROM/blob/4de362064727a0c00167c2914af9e89f7f127888/lib/linalg/NNLS.cpp)
  with one MPI rank and ScaLAPACK. We scale each candidate column to unit
  norm and undo that scaling on output. This adopts the lattice training
  matrix and the libROM solver. The MFEM example has different constraint
  scaling. The final fit used all 59,616 rows and stopped at the 204-point
  budget. The measured maximum normalized component error was 0.009896,
  well above the requested 1e-11 half-gap. The budget termination is important.
- **Standalone LP-EQP** uses the [Yano–Patera LP formulation](https://www.sciencedirect.com/science/article/pii/S0045782518301087)
  adapted to the lattice correction. Minimize the sum of multipliers w,
  with w ≥ 0, |A(w−1)| ≤ δ componentwise and |mean(w)−1| ≤ δ for δ = 0.004.
  These bounds admit many optima. Because each normalized target has
  absolute value at most one, the uniform vector 1−δ is feasible and
  attains the constant constraint's lower bound on total weight. Our
  specialized LP solver starts there and moves to a vertex on that optimal
  face. It selects a direction of least change in the force moments, then
  keeps each new active constraint fixed. The code checks the full set of
  inequalities and the objective lower bound. The returned vertex has 214
  points. This is one optimal rule, with no claim of minimum point count.
  This implementation uses residual and constant constraints. It does not
  fit Jacobians or implement a solution error estimator.
- **libROM + LP** retains the 204 libROM points. We set the mean multiplier
  to 1−1e-5, the lower bound of a tighter volume constraint, and use a
  secondary minimax LP on this face. SciPy's HiGHS dual simplex solver
  minimizes the worst normalized component error subject to a 0.01 cap
  and ±0.1% changes from the volume-rescaled libROM weights. Violated rows
  are added iteratively and all original constraints are checked. This
  hybrid depends on libROM's support and has a separate tolerance. It
  measures the effect of reweighting on a fixed support.

## Screening and limitations

The screening file records development trials rounded to five decimal
places in percent. The unscaled libROM trials included a constant row.
The cap trials used column normalization and a Cholesky factor of the
Gram matrix for faster support screening. The selected 204-point fit was
repeated on the original matrix. Its weights differed by 2.3e-12 or less
in Euclidean norm. The 80- and 100-point trials produced 2.40% and 1.49%
final displacement errors on 64 cells. Fewer samples did not reliably
maintain accuracy. The standalone LP sweep covered δ from 0.0001 to
0.004 on that specimen. The 214-point choice was closest to the baseline
sample count. Tighter bounds can approach the fully integrated reduced
model, which itself has a different error from the sampled baseline.

The mesh has two elements across each strut and uses no self-contact.
All timings are local to this machine. The sparse factorization and
L-BFGS updates remain common costs. Differences of a few milliseconds
between rules should be interpreted in light of the run-to-run scatter.

## Reproduce

From the lattice project folder use the [nonlinear dependencies](../../../README.md#reproduce).
The frozen-rule comparison needs no libROM installation. It regenerates
the field archives and overwrites measurements in this directory.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python nonlinear/run_eqp.py
python nonlinear/check_eqp.py
python nonlinear/plot_eqp.py
```

For a quick check add `--cells 4 --repeats 1` to the first Python command.
To regenerate the fits first, use the commands below, then repeat the
comparison above. The build helper targets the lowercase trailing-underscore
Fortran ABI and compiles only the required unmodified libROM sources.
It needs MPI, HDF5 headers, ScaLAPACK, BLAS and LAPACK. Set CPPFLAGS,
LDFLAGS, CXX or EQP_LIBS as needed for nonstandard library locations.
The measured build used Apple Clang, MPICH 4.3.2, ScaLAPACK 2.2.0 and OpenBLAS.

```sh
git clone https://github.com/LLNL/libROM.git /tmp/lattice-librom
git -C /tmp/lattice-librom checkout 4de362064727a0c00167c2914af9e89f7f127888
sh nonlinear/build_librom_eqp.sh /tmp/lattice-librom /tmp/lattice-eqp
python nonlinear/eqp_fit.py --driver /tmp/lattice-eqp
```

LP vertices can vary with linear algebra libraries. The saved weights are
the reference for reproducing the reported online comparison.
