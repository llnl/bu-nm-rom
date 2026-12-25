# Inflation of a synthetic lung tissue sheet

How much does a stiff region expand when all the air spaces experience
the same pressure? A 16 × 16 sheet contains 256 irregular cavities.
At peak pressure, the 38 cavities in the fourfold-stiffer region gained
**2.60%** in total area, compared with **9.00%** in the surrounding tissue.

[Cycle video](results/inflation.mp4) · [Peak inflation](results/preview.png) · [Local training](#local-training-and-assembly) · [Measurements](results/results.json) · [Frozen basis](results/basis.npz)

[![Training cluster, full and reduced stress, displacement error and regional expansion](results/preview.png)](results/inflation.mp4)

The left panel is a fixed training snapshot at true scale. The two middle
panels magnify the test sheet displacement by 2×. Pink marks cavities in
the stiff region. Color shows the Frobenius norm of the first Piola stress,
clipped at 0.25 for display. The error panel shows the displacement
difference at triangle centroids divided by the peak FEM nodal displacement.
The animation displays all 21 solved equilibria without interpolation.
The lower plot compares total cavity area gains relative to the unloaded
area of each region. The stress and area calculations use true deformation.

## Local training and assembly

![Three training clusters and positive quadrature sites for each geometry](results/training.png)

1. **Generate local data.** Solve 30 seeded 3 × 3 clusters, each with three
   copies of each cavity geometry. Vary their placement, pressure and
   stiffness. Each cluster supplies two equilibrium states at 45% and
   100% of its assigned loading. This produces 540 cell displacements,
   180 per shape. No 16 × 16 trajectory supplies snapshots. We used the
   localized benchmark to explore rank and sampling choices.
2. **Learn compatible bases.** Keep both displacement coordinates at
   every corner. Subtract bilinear corner interpolation, then pool
   parallel edges from all shapes in consistent orientation. Learn eight
   proper orthogonal decomposition (POD) modes per edge. Extend the traces
   into each shape by linear elasticity and learn eight interior POD
   modes per shape from the remaining fluctuations.
3. **Reduce the nonlinear force.** Subtract the exact reference stiffness
   contribution from the internal force. Fit the remaining projected
   force with greedy selection and nonnegative least squares. Only 56,
   56 and 55 of 480 triangles are needed per shape for this term. The
   reference stiffness and cavity pressure forces use exact integration.
4. **Assemble and solve.** Adjacent cells share corner and edge coefficients.
   Both solvers apply a fixed reference tangent with depth-four Anderson
   mixing and stop below a maximum absolute free residual of 1e−9 in their
   respective coordinates. A Schur complement eliminates the eight
   interior corrections per cell in DD-FEM. Reconstruct the complete
   displacement field at every pressure level.

## From local training to the global solve

```mermaid
flowchart LR
    A["Pressure and stiffness vary on 30 clusters<br/>Extract cell displacements from 3 × 3 cavities<br/>Fit eight edge modes and eight interior modes"]
    B["Arrange 256 cavities in a 16 × 16 sheet<br/>Each pair of neighbors shares its corners<br/>and eight coefficients on the common edge"]
    C["Eliminate the eight interior corrections<br/>Solve shared displacements at each pressure<br/>Reconstruct wall stress and air-space expansion"]
    A --> B --> C
```

## Matched cycle benchmark

| Measure | Full FEM | Hyper-reduced DD-FEM |
|---|---:|---:|
| Free displacement coordinates | 135,423 | 6,975 |
| Global correction system | 135,423 | 4,927 |
| Median online time | 6.297 s | 0.310 s |
| Speedup | 1× | 20.31× |
| Relative displacement error | Reference | 0.279% |
| Relative cell area-change error | Reference | 0.142% |
| Relative wall-stress error | Reference | 3.85% |
| Minimum deformation determinant | 0.9712 | 0.9711 |

Times are medians of three alternating-order runs on Apple Silicon with
single-threaded BLAS after warm-up. Both methods solve all 21 load levels
on the same 122,880 triangles. Online time includes displacement reconstruction.
Training took 1.93 s. Setup and factorization took 0.811 s for full FEM
and 0.085 s for DD-FEM. These one-time costs, stress postprocessing,
validation, I/O and rendering are excluded from the online ratio.

Errors divide the norm of the difference by the full FEM norm across the
whole load path. Displacement uses lumped reference areas, stress uses
all triangle areas, and cell area change uses one value per cavity.
The JSON stores fractional errors. Stress is more sensitive to local
gradients than displacement. The reported norm does not bound peak stress.

## Stiffening study

![Air-space expansion at fixed pressure for three stages of local stiffness](results/stiffening.png)

The three maps use the same reference geometry and peak pressure 0.025.
The red outline encloses the same 38 cells. This is a sequence of independent
stiffness settings. Material properties stay fixed within each load path.

| Stiffness field | Regional area gain at peak, FEM | Total area gain at peak, FEM | DD-FEM displacement error | DD-FEM stress error |
|---|---:|---:|---:|---:|
| Uniform baseline | 8.86% | 9.32% | 0.366% | 3.39% |
| 2× in the outlined region | 4.88% | 8.53% | 0.322% | 3.53% |
| 4× in the outlined region | 2.60% | 8.05% | 0.279% | 3.85% |
| Random stiffness from 1× to 2.5× | 5.28% | 5.55% | 0.263% | 3.48% |

The 4× case uses the complete cycle. The other cases use six inflation
levels each, with the same frozen local bases. In the random case the
outlined cells serve only as a measurement region.

## Mechanics and limitations

Each unit square contains a lobulated cavity and five radial layers of
linear triangles. Neighboring wall patches share their outer edges.
With deformation gradient F, J = det F and cell stiffness multiplier μ,
the energy per unit reference area is

    W = μ [ (F:F − 2)/2 − log J + 1.5 (log J)² ].

The potential includes −p times the deformed area of each cavity. The
cycle follows p = 0.025 sin²(πs) for s from 0 to 1. The lower-left corner
is fixed and the lower-right corner has zero vertical displacement to
remove rigid motion. Remaining exterior degrees of freedom are traction free.

This dimensionless, quasi-static model explores mechanical interaction
through shared walls. It does not simulate airway flow, gas exchange,
surface tension, hysteresis or tissue remodeling. Stiffening is a synthetic
mechanical proxy. No clinical calibration or mesh convergence is claimed.

## Reproduce

Use Python 3.11 in this directory. Install FFmpeg on PATH for MP4 output.
The included H.264 video was encoded with macOS AVFoundation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pytest
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q ../../tests/test_lung_tissue.py
python benchmark.py
python render.py
python figures.py
```

Generated files go to `runs/`. Archived files are in `results/`.
[Tests](../../tests/test_lung_tissue.py) cover the pressure potential and
stress derivative, shared traces, projected forces, static condensation,
retraining, unloading and the effect of increasing stiffness.
