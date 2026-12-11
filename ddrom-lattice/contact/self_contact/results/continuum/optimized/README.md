# Faster DD-FEM for the connected solid lattice

[Watch the optimized cycle and results](../DD-FEM-1000-solid-plates.mp4) ·
[Results card](summary1000.png)

The ten-tier cycle took **0.240 s**, a **6.70× speedup** over the
previous DD-FEM implementation and **25.25×** over full FEM in matched
reruns. Each solver followed the same 33 equilibrium states using the same
horizontal reflection symmetry. The tests cover uniform compression of
the [solid-plate model](../README.md). The lateral instability detected at
4% compression still applies. The results after that point describe the
symmetric branch, without tracking post-buckling motion.

## Measurements

| Physical struts | Full FEM | Previous DD-FEM | Optimized DD-FEM | vs. FEM | vs. previous |
|---|---:|---:|---:|---:|---:|
| 64 | 1.689 s | 0.634 s | 0.107 s | 15.84× | 5.95× |
| 1,000 | 6.071 s | 1.611 s | 0.240 s | 25.25× | 6.70× |

The table uses three trials in varying orders with single-threaded BLAS
on Apple silicon. Ratios use unrounded medians. All timers include model
and operator setup from archived bases and rules, contact updates, Newton
solves and recovery of the representative nodal fields at every saved state.
Common geometry, compilation, offline training, disk output, expansion
to full width, verification and rendering are excluded.

Both FEM and DD-FEM solve the full height of one pair column and reflect it
across the width and depth. The 1,000-strut timing therefore represents
20 independently modeled struts and nine plate tiles. It does not predict
the runtime for a fully asymmetric 1,000-strut solve. The direct solver
also uses a linearized elastic predictor on the first and unusually large
steps. The two controls retain their affine predictor. The optimized
ten-tier cycle took 176 Newton iterations versus 184 for prior DD-FEM
and 188 for FEM. The measured speedup combines all changes.

## Numerical changes

| Nonlinear integration points | Full | Previous | Optimized |
|---|---:|---:|---:|
| Strut | 768 | 512 | 244 |
| Plate tile | 1,728 | 1,728 | 128 |
| Ten-tier computational column | 30,912 | 25,792 | 6,032 |
| Equivalent full geometry | 1,545,600 | 1,289,600 | 301,600 |

- The archived strut and plate bases are unchanged. A positive empirical
  quadrature rule for each component matches nonlinear forces and reduced
  Jacobians using saved six-strut full FEM states. The fit normalizes each
  block, uses a squared Jacobian weight of 1e-7, then removes points by
  least-squares deletion and refits the weights. This is a local
  implementation. It does not require the libROM library.
- The reference stiffness is integrated exactly once. A constant matrix
  corrects the sampled energy, force and tangent for the linear elastic
  contribution. Plate fitting uses the symmetry of the plate basis.
- The online solver evaluates the energy, forces and tangents from
  sampled basis gradients. All candidate gaps are evaluated in reduced
  coordinates. Full nodal recovery occurs only at saved states.
- A local saddle-point solve eliminates both struts' 90 interior coordinates
  and the current contact multipliers in each tier. Only the 16 coordinates
  per plate remain in the global solve, giving 48 or 144 global unknowns.
  The ten-tier uncondensed DD-FEM model has 1,044 displacement coordinates.
  The condensed factors are reused until the tangent refreshes.

The rule budgets were selected on these development paths. In the
ten-tier sweep the 128-point strut trial with the 128-point plate rule
and respective squared Jacobian weights 1e-6 and 1e-4 failed the line
search at peak compression. A 192-point strut trial with a 96-point
plate rule and weights 1e-9 and 1e-7 reached 0.04895% maximum global
displacement error. The same selected rule pair was used for both sizes.
The comparisons are development benchmarks, with no claim of blind
generalization to other loads or geometries.

## Error and verification

| Relative error at 6% against full FEM | 64 struts | 1,000 struts | Previous 1,000 |
|---|---:|---:|---:|
| Global displacement | 0.02641% | 0.00732% | 0.00749% |
| Strut displacement relative to lower attachment | 0.11519% | 0.08263% | 0.08445% |
| Plate displacement | 0.00454% | 0.00118% | 0.00119% |
| Top reaction | 0.01408% | 0.01401% | 0.01482% |
| Contact multiplier vector | 0.01901% | 0.01807% | 0.02536% |

Every active contact mask matched FEM across both cycles. Peak contact
counts were 96 and 1,500. Across all loaded states the largest multiplier
errors were 0.2371% or less for 64 struts and 0.1636% or less for 1,000.
Global and local displacement errors reached their maxima at 6%.

The independent check reintegrates each representative field in nodal
coordinates and applies the full-minus-sampled reference stiffness.
It also checks all quadrature point determinants, expands physical fields,
tests gap admissibility and complementarity, and compares ten condensed
steps per size with directly projected global constrained solves, including
asymmetric perturbations. The maximum normalized projected residual was
below 2e-9. The largest relative step difference was below 8e-12.

## Reproduce

Run from contact/self_contact with the original solver dependencies and
archived six-strut training fields, POD bases and FEM reference files.
The fitted rule archive contains the selected p128_7 and s244_7 rules.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmark_solid_eqp.py
python check_solid_eqp.py
python animate_continuum.py
```

To refit the rules, run `python solid_eqp.py` before benchmarking. Refitting
overwrites eqp.npz. The benchmark saves representative nodal fields,
multipliers and reduced histories in solution64.npz and solution1000.npz.
The movie reads solution1000.npz, benchmark1000.json and audit1000.json.
It ends with a nine-second timing and accuracy summary.

[64-strut timings](benchmark64.json) · [64-strut checks](audit64.json) ·
[1,000-strut timings](benchmark1000.json) · [1,000-strut checks](audit1000.json) ·
[Solver](../../../fast_continuum.py) · [Quadrature fitter](../../../solid_eqp.py)
