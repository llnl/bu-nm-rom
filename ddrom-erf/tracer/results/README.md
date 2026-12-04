# Sheared-wind tracer performance

The eight-plume run took **7.36 ms** with DD-FEM and **38.44 ms** with the
full-grid solver over 80 steps. The same 12 modes per patch were reused
for 800 steps. The final relative error grew from 0.96% to 3.83%.

[![Eight tracer plumes move in sheared wind. The panels compare the full grid, DD-FEM and absolute error.](ERF-DD-FEM-Scaleup.gif)](ERF-DD-FEM-Scaleup.mp4)

<details>
<summary>Single-plume animation</summary>

[![A single plume crosses the periodic boundary in the reference and DD-FEM fields, alongside absolute error.](ERF-DD-FEM.gif)](ERF-DD-FEM.mp4)

</details>

<details>
<summary>800-step animation</summary>

[![Eight plumes stretch over 800 steps as the error grows near the lower boundary.](ERF-DD-FEM-Long.gif)](ERF-DD-FEM-Long.mp4)

</details>

## Videos and measured results

Each video compares the tracer fields and shows the absolute error. Times
are median online wall times. Speedup is full-grid time divided by DD-FEM time.

| Video | Grid | Steps | Trials | Full grid | DD-FEM | Speedup | Final relative L² error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Single plume](ERF-DD-FEM.mp4) | 64 × 64 | 80 | 101 | 2.928 ms | 0.654 ms | 4.48× | 1.90% |
| [Eight plumes](ERF-DD-FEM-Scaleup.mp4) | 256 × 256 | 80 | 31 | 38.441 ms | 7.355 ms | 5.23× | 0.96% |
| [Eight plumes, extended run](ERF-DD-FEM-Long.mp4) | 256 × 256 | 800 | 11 | 409.592 ms | 86.092 ms | 4.76× | 3.83% |

The single-plume reference at step 80 is the archived ERF field. The
standalone Python/SciPy solver supplies intermediate states and both
larger references. Its final single-plume field matches ERF to a relative
error of 2.2 × 10⁻¹⁵. These measurements do not time the ERF executable.

## What the timings include

- All runs project the initial condition and reconstruct every output.
  The long movie displays every fourth step. The error calculation uses all
  801 distinct states.
- Online times exclude POD training, operator assembly, rendering and file
  I/O. Including operator setup reduces the single-plume speedup to 2.85×.
- The standalone reference integrates the full sparse stencil. The reduced
  solver uses precomputed time maps and Fourier transforms for fixed wind.
  The larger runs also use a parallel C++ decoder on macOS. The comparison
  measures the combined implementation changes.
- Four single-plume trajectories on 48 × 48 grids supplied the basis.
  The eight-plume problem helped select the training distribution.

Maximum relative mass drift was below 8 × 10⁻¹⁶. Mass conservation does
not guarantee positivity. The minimum predicted value at step 800 was
−0.0378. The lowest 4 m accounted for about 81% of the final squared error.

## Reproduce and inspect

See the [setup instructions](../../README.md). From the tracer directory,
run `python demo.py`, `python scaleup.py` and `python long_run.py`.
The scripts write fresh outputs alongside the code. This directory preserves
the measurements shown in the videos.

[Single-plume timings](benchmark.json) · [Regression metrics](metrics.json) ·
[Scale-up measurements](ERF-DD-FEM-Scaleup.json) · [Long-run measurements and frame errors](ERF-DD-FEM-Long.json)
