# Plant tissue mechanics with DD-FEM

Can a basis learned on nine cells predict how a 900-cell sheet bends? This example tests transfer to a larger domain under a spatial pressure pattern withheld from training.

[![Training, full FEM and DD-FEM](comparison.png)](Plant-Tissue-DD-FEM.mp4)

[Full-resolution movie](Plant-Tissue-DD-FEM.mp4) · [Final frame](comparison.png) · [Original results](results.json) · [Hyper-reduction results](hyper_results.json)

## From local training to the global solve

```mermaid
flowchart LR
    A["3 × 3 pressure-loaded cells<br/>28 equilibria give 252 cell snapshots<br/>Fit five modes per edge and 24 inside"]
    B["30 × 30 cells<br/>Adjacent cells share corner displacements<br/>and coefficients on their common edge"]
    C["Condense local interior corrections<br/>Solve for coupled boundary updates<br/>Recover the bent sheet displacement"]
    A --> B --> C
```

## Optimized interface benchmark

**10.69× online speedup over optimized full FEM** on Apple Silicon over five pressure levels. Both solvers ran five times in alternating order. The comparison uses the ratio of median whole-trajectory times. [All timings, errors and convergence histories](interface_results.json) are available for inspection.

| Solver | Median | Range | One-time ordering and setup |
| --- | ---: | ---: | ---: |
| Optimized full FEM | 3.998 s | 3.930–4.045 s | 0.909 s |
| Hyper-reduced DD-FEM | 0.374 s | 0.354–0.384 s | 0.067 s |

DD-FEM retained **0.718% final relative displacement error** and **0.574% chamber area change error** against the original full FEM solution. The maximum relative L² difference from the previous hyper-reduced solver was 1.79e-09 over all load steps. The minimum deformation determinant across the entire reconstructed mesh was 0.882. The previous hyper-reduced solve took 2.745 s, giving a 7.34× improvement with the new implementation.

On one Linux workstation core with the native material kernel, full FEM took
6.95 s and hyper-reduced DD-FEM took 0.715 s, a **9.72× online speedup**.

### How the interface solve changed

* Both solvers use geometric nested dissection, a precomputed sparse assembly map, single-precision sparse factors, and Anderson mixing of up to six corrections. Residuals and solution updates stay in double precision. Factors are refreshed after 16 corrections or when the residual more than doubles. The stopping threshold remains 1e−9.
* DD-FEM still uses five modes per edge and 24 interior modes. The global correction system contains the vertex displacements and two leading modes per edge, reducing its dimension from 11,010 to 5,520. The other three edge corrections are solved locally and averaged across neighbors. The residual still checks every shared mode. The total number of free reduced coefficients stays at 32,610.
* For the preconditioner, groups of up to five neighboring cells in a row share a tangent, with separate representatives at the ends. The initial undeformed state groups cells by pressure and clamp status. The solver still evaluates the residual independently in all 900 cells at the same 96 triangles per cell.
* The reported run used Apple Silicon, Accelerate BLAS, and the optional C++ kernels. Timing includes assembly, factorization, nonlinear iterations and field reconstruction. Training, model creation, ordering, validation and rendering are excluded. The setup column measures construction of the ordering and preconditioner plan only. Results vary by system.

## Earlier benchmark before the interface optimization

The 30 × 30 test used 129,600 triangles and 149,760 free FEM unknowns. DD-FEM used 32,610 free coefficients, of which 11,010 entered the global solve after local elimination.

| Method | Seconds for five steps | Final displacement error | Final chamber area change error |
| --- | ---: | ---: | ---: |
| Full FEM, original Newton | 35.53 | Reference | Reference |
| Full FEM, modified Newton | 14.37 | <0.001% | <0.001% |
| DD-FEM, original Newton | 6.92 | 0.911% | 0.563% |
| DD-FEM, modified Newton | 2.97 | 0.911% | 0.563% |
| **Hyper-reduced DD-FEM, modified Newton** | **2.75** | **0.718%** | **0.574%** |

**5.23× faster than full FEM with the same modified Newton strategy**, or 12.94× relative to the original full FEM. The combined improvement over original DD-FEM is 2.52×. Holding the nonlinear solver fixed, sampling alone gives 1.08×. Most of the improvement over original DD-FEM comes from the predictor and tangent reuse.

| Load | DD-FEM displacement error | Hyper-reduced displacement error | Hyper-reduced area change error |
| --- | ---: | ---: | ---: |
| 20% | 0.258% | 0.414% | 0.399% |
| 40% | 0.385% | 0.266% | 0.419% |
| 60% | 0.532% | 0.308% | 0.453% |
| 80% | 0.704% | 0.483% | 0.502% |
| 100% | 0.911% | 0.718% | 0.574% |

At full load, the sampled displacement differs from fully integrated DD-FEM by 0.240% in relative L². Its lower final error against FEM in this case can reflect cancellation of errors. The minimum deformation determinant across all elements and five sampled solutions was 0.882. Offline training and POD took 1.18 s, with 0.27 s more to fit quadrature using the same training states.

Measured on macOS arm64 with Python 3.13, NumPy 2.3.4 and SciPy 1.16.3.

## What the example represents

This is a dimensionless, plant-inspired mechanics benchmark. Each repeating cell is a rectangular elastic region with a rounded chamber. The left edge of the sheet is clamped. The remaining exterior is traction free. The pressure in each chamber acts on its deformed boundary. The higher pressure at the top makes the upper rows expand more, bending the free end downward. The animation shows true geometric scale. It interpolates between equilibria and does not represent physical time.

Each 1.6 × 1 cell has 144 linear triangles in three layers around a chamber. The two-dimensional compressible neo-Hookean energy density is

    W(F) = (F:F − 2)/2 − log J + 1.5 (log J)²,   J = det F.

Each chamber adds −p times its current area to the potential energy. The code differentiates this area exactly and retains the pressure contribution to the Newton tangent. The pressure term stays exact in every variant. Hyper-reduction applies only to the wall material.

This experiment isolates elastic response. It has no measured material parameters, growth law, fluid transport, or biological validation. A match to the full model measures reduction error on this mesh. It does not establish mesh convergence or accuracy for a particular plant.

## Local training and transfer

1. Solve 28 small 3 × 3 problems with five uniform pressures and 23 independent random pressure fields. Keep one converged state per load, yielding 252 cell snapshots. Augment those deformations with rigid rotations of ±0.22 radians.
2. Keep the two displacements of each corner. Learn five POD modes per edge after removing the linear endpoint interpolation, with separate horizontal and vertical bases. Neighboring cells share corner and edge coefficients, enforcing continuity.
3. Extend the boundary values through each wall using the reference elastic stiffness. Learn 24 interior POD modes from the remaining fluctuations. Freeze the local representation before building the test sheet.
4. Increase the domain from 3 × 3 to 30 × 30 cells at fixed cell size. Ramp a bottom-to-top linear pressure profile from zero to 0.005–0.090 in five equal steps. The organized gradient and large sheet are held out. Local pressures are within the training range. The clamp, material and cell geometry are unchanged.
5. Solve the reduced Galerkin equations. Eliminate the interior Newton increments cell by cell using an exact Schur complement, solve for the globally coupled boundary increments, and recover the interior increments.

## Hyper-reduction

The small-domain displacement snapshots, augmented with ±0.15 radian rotations, are projected into the existing local basis. Each triangle contributes a column of projected forces. An area constraint is included as a weighted least-squares row. QR compression, backward elimination and nonnegative least squares select 96 triangles with positive weights. The budget was chosen after an 8 × 8 screening study. The 30 × 30 test fields are never used to fit the weights.

The same rule is applied in all 900 cells, reducing material evaluations per residual from 129,600 to 86,400. The orange dots in the movie track the sampled triangle centroids of the upper-right cell. The solver uses the same weights for residual and tangent. A separate postprocessing check evaluates geometry on every triangle, including omitted ones.

The earlier modified Newton runs extrapolate from up to three prior equilibria and reuse a factorization for up to nine corrections. The tangent is refreshed sooner if the residual exceeds 60% of its previous value. Full FEM and both reduced variants use the same rule. All errors use original full FEM as the reference.

## Reproduce

Run these commands from this directory with Python 3.11 or newer. Install FFmpeg with H.264 support on the system path for the movie and GIF.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
# Optional native material kernel
if [ "$(uname)" = Darwin ]; then
  clang++ -std=c++17 -O3 -ffast-math -dynamiclib material.cpp -framework Accelerate -o material.dylib
elif [ "$(uname)" = Linux ]; then
  c++ -std=c++17 -O3 -fPIC -shared material.cpp -o material.so
fi
python check.py
python tissue.py
python benchmark_hyper.py
python benchmark_interface.py
python render.py
```

The check covers geometric area, continuity, clamping, finite-difference tangents, Galerkin projection, and equivalence of condensed and uncondensed Newton updates. The solver writes results.json and fields.npz in the working directory. The hyper-reduction benchmark reads those files, regenerates the same small training set, and writes hyper_results.json and hyper_fields.npz. The interface benchmark uses both pairs and writes interface_results.json and interface_fields.npz. The renderer uses the new solution fields. Dense products use Accelerate on macOS and SciPy's BLAS elsewhere. Without the optional native build, NumPy evaluates the material law. The checks also cover sampled tangents, recovery of full quadrature, and modified Newton agreement. The supplied animation labels describe the default experiment. For a quick solver-only run, use a separate output directory and run `python ../tissue.py --n 8 --steps 3` from there.

## Timing and error definitions

Each timing sums five wall-clock intervals, including nonlinear residuals, assembly, sparse direct solves, and reconstruction of cell displacements. The earlier benchmarks use SciPy SuperLU with COLAMD ordering and a maximum absolute free residual threshold of 1e−9 in their respective coordinates. The full model uses a conventional assembled solve. The reduced model also uses local static condensation, so the speedup reflects both reduction and the solver strategy. Training, initial model construction, error calculations, file output, and rendering are excluded. In the earlier benchmark, each full FEM variant and original DD-FEM ran once. The two modified Newton DD-FEM timings are medians of three runs in alternating order. The JSON contains individual run totals and last-run step details. Timings vary by hardware and software.

Displacement error is the relative L² norm over the reference elastic material, integrated exactly for piecewise linear fields. Chamber area change error is the Euclidean norm of the difference between the two vectors of chamber area changes, divided by the norm of the full-model changes. The second metric tests local expansion even when global displacement is dominated by bending.
