# A traveling contraction wave in a myocardial sheet

A Gaussian pulse activates fibers from left to right. The local fiber angle
varies from −55° at the bottom to +55° at the top. A shared POD basis learned
on a 3 × 3 sheet predicts the deformation of a 30 × 30 sheet with 100 times
the training area. No full-sheet solutions enter the fit.

[MP4](results/wave.mp4) · [Still frame](results/preview.png) · [Animation metrics](results/animation.json) · [Timing study](results/coarse_steps.json) · [Frozen local map and quadrature](results/fit.npz)

[![Activation and fiber directions, full FEM and hyper-reduced DD-FEM fiber strains, error and right-edge reaction](results/preview.png)](results/wave.mp4)

Full FEM solves all 41 load positions. Hyper-reduced DD-FEM solves every
other position, including both endpoints. A cubic spline through these 21
displacement fields supplies the 20 intermediate frames. Orange circles
mark solves and a teal diamond marks the current interpolated frame.
Strain and reaction are recomputed from each displacement field. The two center panels magnify
displacement by 4× and show the actual fiber strain, averaged over the two
triangles of each square. Blue indicates shortening. The error panel uses a
linear scale near zero and a logarithmic scale above 0.003% of the maximum
full FEM displacement. The dark vertical line in the plot tracks the current
step. The dimensionless reaction curves nearly coincide.

## From local training to the global solve

```mermaid
flowchart LR
    A["64 activated 3 × 3 sheets<br/>Vary fiber direction and pulse loading<br/>Fit edge and interior POD from patch<br/>displacements and quadrature from stresses"]
    B["30 × 30 patches<br/>Four edge modes and both corner<br/>displacements are shared on each boundary<br/>Eight interior modes belong to each patch"]
    C["Apply the traveling contraction wave<br/>Eliminate interior corrections and solve<br/>global equilibrium for sheet displacement,<br/>fiber strain and boundary reaction"]
    A --> B --> C
```

![One of the seeded training problems, showing displacement magnitude on its nine patches](results/training-patch.png)

Patch boundaries are drawn on the undeformed mesh. Color shows the displacement magnitude returned by the first seeded full-order solve in [snapshots](train.py).

## Measured performance

| Method | Free DOFs | Global linear solve | Triangles per force evaluation | Median online | Speedup | Displacement error | Fiber strain error | Reaction error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full FEM, 41 solves | 115,680 | 115,680 | 115,200 | 10.078 s | 1.00× | Reference | Reference | Reference |
| DD-FEM, full integration, 41 solves | 16,380 | 9,180 | 115,200 | 3.077 s | 3.28× | 0.00880% | 0.322% | 0.00107% |
| Hyper-reduced DD-FEM, 41 solves | 16,380 | 9,180 | 35,100 | 1.382 s | 7.29× | 0.0238% | 0.587% | 0.00190% |
| **Hyper-reduced DD-FEM, 21 solves + cubic spline** | 16,380 | 9,180 | 35,100 | **0.751 s** | **13.42×** | **0.0808%** | **0.712%** | **0.0241%** |

Medians cover three runs per method with cyclically rotated order on Apple
Silicon, single-threaded BLAS, Python 3.11.18, NumPy 2.4.6 and SciPy 1.17.1.
Each method gets one untimed warm-up solve. Each timed trajectory starts
from zero and includes activation, nonlinear iteration, linear solves and
full displacement reconstruction, including spline interpolation for the
21-solve trajectory. Training, setup, verification, file output and rendering
are excluded. The [original equal-step benchmark](results/results.json)
records setup and training costs separately.

Errors are relative norms over the complete trajectory. For displacement,
the numerator is the square root of the sum of squared nodal errors weighted
by lumped triangle areas across all frames. The denominator uses the same
norm of the reference displacements. Fiber strain uses all triangle centroids
and reaction uses the right-edge horizontal force at all steps. Reported JSON
errors are fractions. The largest pointwise displacement discrepancy in the
21-solve animation was 0.395% of the peak full FEM displacement. The minimum
deformation determinant on the complete mesh stayed above 0.83 for all methods.

## Mechanics

The sheet consists of solid unit square patches with 8 × 8 subdivisions and
128 linear triangles each. The left edge is fixed, the upper and lower edges
are free, and distributed horizontal springs of stiffness 0.8/n on the right
provide a load against which the sheet contracts. Here n is the number of
patches per side. This spring scaling keeps the total boundary stiffness
constant as the sheet grows.

For deformation gradient F, J = det F, unit reference fiber f and fiber
stretch λ = ‖F f‖, the energy density at a prescribed tension T is

    W = μ/2 (F:F − 2 − 2 log J) + Λ/2 (log J)²
        + a/(2b) [exp(b max(λ² − 1, 0)²) − 1] + T (λ − 1).

The constants are μ = 1, Λ = 4, a = 0.45 and b = 3. The passive fiber
contribution stiffens only in extension. Differentiating the last term
gives the active nominal stress T (F f / λ) ⊗ f. The plotted strain is λ − 1.
For normalized coordinates (x,y), the fiber angle is 55°(2y − 1).
The activation is 0.30 exp[−0.5 ((x − c)/0.115)²], with c advancing from
−0.30 to 1.30. Each step solves mechanical equilibrium independently of
inertia. Normalized time labels the loading sequence.

This is a synthetic, compressible 2D mechanics benchmark. It prescribes activation
and omits electrophysiology, fluid coupling and out-of-plane deformation.
Agreement with full FEM measures reduction error on this mesh. It does not
establish mesh convergence, near-incompressibility or clinical validity.

## Local training, assembly and solution

1. Solve 64 small problems with a fixed seed. Vary the fiber angles, gradients,
   pulse directions, widths and strengths, and include patchwise random loads.
   Extract the 576 patch displacement and stress snapshots.
2. Preserve both displacements at each corner. Subtract bilinear corner
   interpolation and fit four POD modes per edge, pooling opposite edges
   in consistent order. Extend boundary data with a linear elastic solve.
   Fit eight interior modes to the remaining fluctuations. The resulting
   local displacement map has 162 rows and 32 columns.
3. Share corner and edge coefficients across patches. Project the internal
   forces onto this map and assemble the global equilibrium equations.
   For the sampled variant, greedily fit nonnegative integration weights to
   projected forces, gradients and spatial moments. The 40-point budget
   yielded 39 positive weights per patch. The boundary springs remain exact.
   A smaller 12 × 12 exploratory sweep informed rank and sample budget choices.
4. Apply the same fixed isotropic reference tangent and depth-four Anderson
   acceleration to all three models. DD-FEM eliminates interior corrections
   locally by an exact Schur complement of that tangent. The reference
   tangent always uses all triangles. The nonlinear stopping criterion is
   a maximum absolute free residual below 1e−9 in each model's coordinates.
   A projected equilibrium does not imply a zero full-space residual.

## Reproduce

Use Python 3.11 or newer in this folder. FFmpeg on PATH is optional for MP4.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python check.py
python benchmark.py
python coarse_steps.py
python render.py
```

For a quick smoke test, use `python benchmark.py --n 6 --frames 11 --repeats 1`.
The timing study and renderer require the default 41 frames. Rerun the
default benchmark after a smoke test. The renderer repeats the 21 solves,
checks the reconstructed trajectory against the timing study and writes
media and `animation.json` to `runs/coarse/`. The archived measurements and media in `results/`
are separate. The included MP4 was encoded from the same 41 PNGs with macOS
AVFoundation. The renderer uses FFmpeg when available and always writes a GIF.
The benchmark refits the local model from scratch. SVD signs and selected
quadrature sites can vary with numerical libraries.

The checks cover the energy derivative, positivity and normalization of
quadrature weights, compatibility, reduced versus projected full forces,
convergence and static condensation. The benchmark also checks every frame
for interface continuity, the clamp and noninversion on all triangles.

## Coarser activation increments

After the default benchmark, run `python coarse_steps.py` to compare fully integrated and
hyper-reduced DD-FEM at 41, 21 and 11 equilibria against 41 full FEM solutions.
The script uses the fit and phase coordinates from `runs/`, checks the full FEM
solutions against the original run, and writes `runs/coarse_steps.json`.
[Recorded comparison](results/coarse_steps.json) includes linear and cubic
interpolation, errors at solved steps and errors at skipped steps alone.

In the three-run comparison used for the animation, the full FEM median was 10.078 s.
The following times include reconstruction of all 41 outputs using a cubic
spline through the solved displacement fields. Strain and reaction are
evaluated from those displacements. Metrics use the same full-trajectory
norms as above.

| Hyper-reduced DD-FEM equilibria | Online time | Speedup vs 41 FEM solves | Displacement error | Fiber strain error | Reaction error |
|---:|---:|---:|---:|---:|---:|
| 41 | 1.382 s | 7.29× | 0.0238% | 0.587% | 0.00190% |
| 21 | 0.751 s | 13.42× | 0.0808% | 0.712% | 0.0241% |
| 11 | 0.411 s | 24.54× | 2.933% | 8.078% | 1.860% |

The 21-solve schedule retains the moving strain pattern much better than
the 11-solve schedule. Linear interpolation at 21 solves gave 4.09% strain
error. The cubic spline uses later states and is intended for offline
reconstruction. Interpolated frames do not enforce mechanical equilibrium.
These speedups combine model reduction and fewer load steps.
