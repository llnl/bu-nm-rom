# Jacobian matching for nonlinear lattice compression

A single rule uses 178 of 448 Gauss points per cell, down from 204 in the
[original libROM comparison](../README.md). This saves 12.75% of sampled
evaluations on the original 1,000-cell load path. Setup plus eight load
steps took 2.389 s versus 2.456 s, a 2.7% reduction. Only the nonlinear
correction uses sampling. Linear terms, condensation, global solves and
optimizer updates still contribute to runtime.

![Relative errors across all eight steps for both loads](errors.png)

[Weights and bases](rules.npz) · [Timing and error histories](benchmark.json) ·
[Reintegration checks](audit.json) · [Training implementation](../../../../jacobian_eqp.py)

## Accuracy against nonlinear FEM

Displacement is the relative Euclidean norm over all nodal components.
Reaction and energy use absolute relative differences. All errors are
percentages at the last step except the peak displacement column, which
covers the entire path from 1% to 8% nominal compression.

| Cells and load | Points | Final displacement | Peak displacement | Reaction | Energy | Median seconds |
|---|---:|---:|---:|---:|---:|---:|
| 64 | 204 | 0.1500 | 0.1500 | 0.02613 | 0.03068 | 0.1153 |
| 64 | 178 | 0.1576 | 0.1576 | 0.02556 | 0.03050 | 0.1054 |
| 216 | 204 | 0.1052 | 0.1606 | 0.01171 | 0.03075 | 0.3946 |
| 216 | 178 | 0.1214 | 0.1543 | 0.01161 | 0.03302 | 0.3626 |
| 1,000 | 204 | 0.1494 | 0.2002 | 0.00867 | 0.04016 | 2.4557 |
| 1,000 | 178 | 0.1458 | 0.1741 | 0.00859 | 0.04267 | 2.3891 |
| 1,000 shifted | 204 | 0.4428 | 0.4428 | 0.01506 | 0.05212 | — |
| 1,000 shifted | 178 | 0.3678 | 0.3678 | 0.01647 | 0.05588 | — |

The three original sizes informed budget and penalty selection. The
separate transfer test moved the load center from (0.72, 0.38) to
(0.35, 0.64) in normalized coordinates after selection. It used a fresh
full FEM solve and one run per rule. The original cases reuse saved FEM
fields and time each reduced model four times in rotating order. On 1,000
cells the ranges were 2.438–2.472 s and 2.372–2.397 s for 204 and 178
points, respectively. Both took 132 evaluations, or 26,928,000 and
23,496,000 sampled point evaluations. Timings exclude offline training.

The smaller rule preserves the approximate accuracy level. Some quantities
worsen, including final displacement on smaller lattices and energy on the
1,000-cell lattice. On the original 1,000-cell case the peak free projected
residual after full reintegration rose from 0.0612% to 0.0899% of reaction.
The original 204-point rule remains available and unchanged.

## What contributes at 178 points?

| Fit | Original final displacement error | Shifted final displacement error |
|---|---:|---:|
| Force only, all candidates | 0.4572% | 0.6173% |
| Force and work, pruning the original rule | 0.3758% | 0.3800% |
| Force, work and Jacobians, pruning the original rule | 0.1458% | 0.3678% |

The last two rows isolate the effect of adding the tangent terms to the
same selection procedure. The gain is much larger on the original load.

## Offline method

The 13 face modes and 32 interior modes are unchanged. All fitting data
come from the 2 × 2 × 2 training lattice and rigid tilts of those snapshots.
The fit uses weighted least squares with soft Jacobian constraints.

- Match the 448-point projected force correction on 432 local states.
  Match its derivatives along two tilt directions and one compression
  direction on 48 states, plus the complete symmetric 138 × 138 reduced
  tangent on eight of those states. The normalized mean-square weights
  are 1 for force, 0.1 for tilts, 0.05 for compression and 0.001 for full tangents.
- Preserve the original 204-point rule's generalized work and its
  derivatives along the three motions on the 432 states. Both blocks
  have weight 3,000. This protects the validated rule's response.
- Starting from its 204 points, remove one point at a time using the
  increase in refitted squared error. Eliminate negative coefficients first.
  Factor the retained Gram matrix and pass the compressed system and
  explicit target to libROM's unmodified CAROM::NNLSSolver for nonnegative
  weights. The Python code selects the support. The C++ driver accepts a
  custom right-hand side. The online solver needs no Jacobian assembly.

A centered finite difference check of the projected tangent gave a maximum
relative discrepancy of 1.52 × 10⁻⁹ over three directions. An independent
nodal kernel checked boundary conditions, reaction balance, energy,
displacement and sampled equilibrium for all 128 reduced states. The
sampled residuals were below 1.01 × 10⁻⁸ relative to reaction. Full
reintegration found positive deformation determinants everywhere.

## Reproduce

From ddrom-lattice, use the [nonlinear dependencies](../../../../README.md#reproduce).
Use the archived weights for the online benchmark. The scripts overwrite
their corresponding results. The field archives are regenerable.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Only needed if the parent fields_4.npz, fields_6.npz or fields_10.npz are missing
python nonlinear/run_eqp.py
python nonlinear/run_jacobian.py
python nonlinear/check_jacobian.py
python nonlinear/plot_jacobian.py
```

To refit first, use the [pinned libROM build instructions](../README.md#reproduce)
with the updated driver and the original parent rules.npz. Then run the
following before the online benchmark.

```sh
sh nonlinear/build_librom_eqp.sh /tmp/lattice-librom /tmp/lattice-eqp
python nonlinear/jacobian_eqp.py --driver /tmp/lattice-eqp --cap 178
```

Other budgets are exploratory. The fit rejects rules if the requested
number of positive coefficients cannot be recovered.
