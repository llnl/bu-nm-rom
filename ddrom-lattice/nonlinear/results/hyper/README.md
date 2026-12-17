# Hyper-reduction for nonlinear lattice compression

The [optimized hyper-reduced solver](condensed/README.md) uses direct sampled gradients and static condensation. On 1,000 cells it ran 4.92× faster than full FEM with 0.165% final displacement error.

The same 207 quadrature points and weights per cell are reused throughout
the lattice. On 1,000 cells this reduces the number of nonlinear material
evaluations per residual from 448,000 to 207,000. The 13 interface and 32
interior modes are unchanged. The sampled solver took 16.0% less time than
fully integrated DD-FEM and 70.2% less time than full FEM.

[![Compression and quadrature samples in one top cell](compression.png)](compression.mp4)

[Animation](compression.mp4) · [Final state](compression.png) ·
[Reaction curve](reaction.png) · [Timings and errors](benchmark.json) ·
[All-point checks](audit.json) · [Frozen rule and bases](rule.npz)

## Matched measurements

| Cells | Full FEM | DD-FEM | Hyper-reduced | vs. FEM | vs. DD-FEM | Displacement error | Reaction error |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.287 s | 0.184 s | 0.152 s | 1.90× | 1.21× | 0.196% | 0.0383% |
| 216 | 1.358 s | 0.681 s | 0.550 s | 2.47× | 1.24× | 0.136% | 0.0242% |
| 1,000 | 11.889 s | 4.218 s | 3.542 s | 3.36× | 1.19× | 0.165% | 0.0220% |

Each time is the median of three runs, rotating solver order on macOS
with Accelerate. The timed section includes model assembly, preconditioner
factorization, the eight-step ramp to 8% nominal shortening and reconstruction
of all nodal fields. Common mesh generation, compilation, training, disk I/O,
visualization and offline checks are excluded. The quadrature fit took 0.82 s
including regeneration of the small training snapshots. All three methods use
the same continuation, solver, geometry, load profile and relative tolerance
of 1e-8 in their respective equations. The coarse mesh uses two elements
across each strut. Contact is excluded.

Errors are relative to full FEM at the final step. On 1,000 cells the maximum
relative displacement error across all steps was 0.2023%. At the final step
the sampled strain energy differed by 0.0488% from full FEM. Reintegrating
the saved displacement at all points gave a 0.0561% energy difference.
The full and sampled reactions were 82.623 and 82.641 kN.

## What the sampling changes

The potential is the exact reduced quadratic small-strain energy plus a
weighted sum of the neo-Hookean energy minus its quadratic part. Each
sample uses the same weight for the energy and its first variation.
The initial stiffness therefore stays exact. Forces are still projected
through the cell basis and shared interface coordinates. Reconstruction,
projection and the sparse preconditioner still cost time.

The training matrix uses 240 local states from six five-step compression
histories on a 2 × 2 × 2 specimen. Four rigid tilts of ±0.10 radians about
the horizontal axes augment a deterministic subset of 48 states. The
fit targets projected nonlinear force corrections and includes both
plate traces. Greedy selection with nonnegative least squares retained
207 positive weights from 208 candidates. All three specimen sizes were
examined while choosing the sampling budget. These figures are benchmarks
on a known loading family. Independent loading cases remain untested.
The smaller displacement error than fully integrated DD-FEM in this example
can reflect cancellation of quadrature and basis errors.

The right panel tracks the top cell nearest the peak imposed displacement,
recentered at each step. Orange markers are sampled Gauss points. Pale
markers are omitted during the solve. Both sets move with the interpolated
nodal deformation. All frames use actual equilibria at true deformation scale.

## Checks and reproduction

The all-point rule recovered the fully integrated DD-FEM trajectory on
eight cells to relative difference 1.66e-13. A directional finite difference
checks the sampled energy gradient. All saved states passed the displacement
and reaction-balance checks. The smallest deformation determinant over all
points on the final 1,000-cell state was 0.774. The sampled equations
converged to relative residual 7.24e-9. Re-evaluation in the fully integrated
reduced equations gave 5.83e-4. Skipped points are checked offline only.

Use the [nonlinear example dependencies](../../README.md#reproduce) and run
from the lattice project directory. The default uses the frozen rule and
bases. Add `--fit` to the first Python command to regenerate the rule from
`nonlinear/results/basis.npz`. A short run can use `--cells 4 --repeats 1`.
These commands replace measurements and visualizations in this directory.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python nonlinear/run_hyper.py
python nonlinear/check_hyper.py
python nonlinear/render.py --hyper
sh nonlinear/preview.sh --hyper
```
