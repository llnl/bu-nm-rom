# Finite-strain compression of a 3D lattice

The [matched benchmark](results/hyper/eqp/jacobian/global/matched/README.md)
applies the same solver optimizations to both methods. On 1,000 cells,
DD-FEM took 1.228 s versus 5.288 s for optimized full FEM, a **4.31× speedup**
with 0.146% final displacement error. The shifted load gave 4.28× speedup.
The [earlier 9.78× comparison](results/hyper/eqp/jacobian/global/README.md)
used the original full FEM solver.

The [original condensed solver](results/hyper/condensed/README.md) uses direct sampled gradients and static condensation. On 1,000 cells it ran 4.92× faster than full FEM with 0.165% final displacement error.

A shared basis learned on a 2 × 2 × 2 lattice predicted off-center compression
of a 10 × 10 × 10 specimen. At the final load, the maximum displacement in
the x direction was **6.60 mm with nonlinear FEM**, **6.55 mm with DD-FEM**
and **2.71 mm with linear FEM**. The vertical reaction alone obscures much
of this difference. The linear model underpredicts the reaction by 2.33%,
while its relative displacement difference is 40.87%.

[![Eight converged load increments and the lateral response](results/compression.png)](results/compression.mp4)

[Movie](results/compression.mp4) · [Final state](results/compression.png) ·
[Force curve](results/reaction.png) · [Measurements](results/benchmark.json) ·
[Linear comparison](results/linear_comparison.json) · [Basis](results/basis.npz)

## Quadrature comparison

The [Jacobian-matched libROM rule](results/hyper/eqp/jacobian/README.md)
uses 178 points per cell, down from 204. On the 1,000-cell benchmark it
reduced median runtime by 2.7% with 0.146% final displacement error and
0.0086% reaction error. The report includes a shifted load and two
same-budget controls.

The [libROM and LP-EQP benchmark](results/hyper/eqp/README.md) compares
four frozen rules on the same condensed solver. The 204-point libROM
rule achieved 0.149% final displacement error and 0.0087% reaction error
on 1,000 cells. Runtime was comparable to the original 207-point rule.

## From local training to the global solve

```mermaid
flowchart LR
    A["Six loading profiles on eight solid cells<br/>Five equilibria per profile supply snapshots<br/>Fit face and interior POD and sampled quadrature"]
    B["Tile 1,000 cells<br/>Each neighboring pair shares face coordinates<br/>Interior modes and quadrature evaluations<br/>remain local to each cell"]
    C["Advance nonlinear equilibrium through eight loads<br/>Reconstruct nodal displacements and sum<br/>the projected vertical platen reactions"]
    A --> B --> C
```

## Hyper-reduction

The [sampled nonlinear solver](results/hyper/README.md) reuses these POD
bases and evaluates 207 of 448 Gauss points per cell. On the 1,000-cell
specimen it ran 3.36× faster than full FEM and 1.19× faster than fully
integrated DD-FEM, with 0.165% final displacement error.
[Watch the sampled points move](results/hyper/compression.mp4).

## Measured transfer performance

| Cells | Free DOFs, full → reduced | Full FEM | DD-FEM | Speedup | Displacement error | Reaction error | Energy error |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4³ | 21,741 → 5,325 | 0.289 s | 0.180 s | 1.61× | 0.262% | 0.0489% | 0.0452% |
| 6³ | 72,249 → 17,097 | 1.356 s | 0.659 s | 2.06× | 0.238% | 0.0351% | 0.0464% |
| 10³ | 330,297 → 75,897 | 11.978 s | 4.240 s | 2.82× | 0.269% | 0.0325% | 0.0555% |

Times are medians of three runs on macOS with Accelerate, alternating solver
order. Each run includes assembly and factorization of the initial stiffness
preconditioner, eight nonlinear load steps and nodal reconstruction. Common
geometry construction, compilation, offline training (0.67 s), disk I/O and
plotting are excluded. Excluding preconditioner setup, the 10³ ramp took
9.07 s and 3.56 s respectively. Both methods integrate all 448,000 Gauss
points on that specimen. This baseline uses full integration.

Errors compare the final state with nonlinear FEM on the same mesh. The
displacement measure uses the Euclidean norm of all nodal components. Force
and stored energy use absolute relative differences. Vertical reactions are
summed over prescribed top coordinates after projection, including their
interior extensions. The final reactions were 82.623 and 82.650 kN.
The displacement error peaked at the final step for all three sizes.

## Model and training

- The geometry, material constants and in-plane pins follow the linear example.
  The pitch is 10 mm, E is 1 GPa and Poisson's ratio is 0.3. Each cell has
  56 trilinear solid hexahedra and two elements across each strut. This is the
  coarse mesh. Mesh convergence of the nonlinear solution remains untested.
- The compressible neo-Hookean strain energy per reference volume is
  W = μ/2 (tr(FᵀF) − 3) − μ log J + λ/2 (log J)² with J = det F. The code
  uses eight Gauss points per element and rejects trial states with J ≤ 0.
- The bottom has zero vertical displacement. The top follows a prescribed
  vertical profile, with tangential motion free. The test profile is
  0.6 + 0.9 exp(−((x−0.72)² + (y−0.38)²)/0.065) in normalized coordinates.
  Its amplitude increases by 1% of specimen height per step up to 8%.
  Peak local shortening reaches 11.96% on the 10³ specimen.
- Six training profiles cover uniform, tilted, bilinear and quadratic loading.
  Each supplies five converged states up to 10% nominal shortening. The
  off-center Gaussian is absent from training. The 4³ test informed the
  interior rank choice. The larger tests reuse those ranks and bases unchanged.
- Six rigid traces and seven learned modes per face share coefficients between
  neighbors. Top and bottom faces retain nodal coordinates. A linear harmonic
  extension carries face displacements inside each cell. Another 32 POD modes
  per cell approximate the nonlinear interior corrections and vanish on its faces.
- Both models use displacement continuation, a linear predictor and limited-memory
  BFGS with backtracking. The free residual norm divided by the larger of 1 N
  and the absolute top reaction must fall below 1e-8 in each model's coordinates.
  The minimum final J was 0.780 for FEM and 0.774 for DD-FEM. Positive J and
  equilibrium alone do not establish stability or exclude self-intersection.
  Contact and post-buckling branch tracking are outside this example.

## Reproduce

For the **4.31× matched comparison**, follow the [matched reproduction instructions](results/hyper/eqp/jacobian/global/matched/README.md#reproduce) after installing the dependencies below. The following commands reproduce the original fully integrated example and movie.

Use Python 3.11 or later and a C99 compiler named cc. Movie generation also needs FFmpeg with libx264.
Run from the ddrom-lattice directory. The scripts reuse the sibling linear
folder. The macOS solver uses clang and Accelerate. Other platforms use SciPy
SuperLU and may need considerably more memory or time.

```sh
python -m pip install -r requirements.txt
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python nonlinear/benchmark.py --cells 4 6 10 --repeats 3
python nonlinear/check.py
python nonlinear/compare_linear.py
python nonlinear/render.py
sh nonlinear/preview.sh
```

For a quick run, use `--cells 4 --repeats 1`. Running the scripts replaces
the results. The renderer uses the largest case in the current JSON and
shows the undeformed geometry followed by eight computed equilibria at true
scale. The field archives contain one row of nodal displacements in meters
per load step for each solver.

The checks cover rigid motion, inverted elements, energy and tangent
derivatives, the small-strain stiffness limit, interface continuity,
prescribed displacements, reaction balance and free residuals at every step.
A complete face and interior basis on eight cells reproduced the full
two-step trajectory to a relative difference of 2.4 × 10⁻¹⁵.
