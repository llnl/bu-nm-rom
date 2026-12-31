# Sheared-wind tracer performance

The [joint LSPG study](../joint_lspg/README.md) adds mixed-size patches,
[matched comparisons with this solver](../joint_lspg/upstream/README.md)
and exact-transport errors. Its speedups use a fine Fourier baseline.
The historical results below use the original sparse baseline.

With the single-threaded NumPy decoder, the eight-plume solver achieved
**2.43× at 80 steps and 2.50× at 800 steps** against the serial SciPy
reference. Parallel C++ decoding raised the reported ratios to 5.23× and
4.76×. The same 12 modes per patch gave 0.96% and 3.83% final error.

![Eight tracer plumes move in sheared wind. The panels compare the full grid, DD-LS-ROM and absolute error.](ERF-DD-FEM-Scaleup.gif)

<details>
<summary>Single-plume animation</summary>

![A single plume crosses the periodic boundary in the reference and DD-LS-ROM fields, alongside absolute error.](ERF-DD-FEM.gif)

</details>

<details>
<summary>800-step animation</summary>

![Eight plumes stretch over 800 steps as the error grows near the lower boundary.](ERF-DD-FEM-Long.gif)

</details>

## From local training to the global solve

```mermaid
flowchart LR
    A["Single plumes in sheared wind<br/>Four 48 × 48 training grids<br/>Extract 8 × 8 tracer snapshots<br/>Keep the constant and 11 POD modes"]
    B["Eight plumes on 256 × 256 cells<br/>Reuse wide_pod_12.npy on 32 × 32 patches<br/>The projected advection stencil couples<br/>horizontal neighbors periodically"]
    C["Advance patch coefficients with the<br/>RK3 time map in Fourier space<br/>Decode each patch to recover concentration"]
    A --> B --> C
```

![An 8 × 8 training patch cropped from a single-plume trajectory](training-patch.png)

Step 40 of the first [wide-distribution training case](../pod_study.py) shows the tracer concentration. The box identifies the same cells enlarged on the right.

## Videos and measured results

Each video compares the tracer fields and shows the absolute error. Times
are median online wall times. Speedup is full-grid time divided by DD-LS-ROM time.

| Video | Grid | Steps | Trials | Full grid | DD-LS-ROM | Speedup | Final relative L² error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Single plume](ERF-DD-FEM.gif) | 64 × 64 | 80 | 101 | 2.928 ms | 0.654 ms | 4.48× | 1.90% |
| Eight plumes, serial NumPy | 256 × 256 | 80 | 31 | 40.786 ms | 16.813 ms | 2.43× | 0.96% |
| Eight plumes, serial NumPy | 256 × 256 | 800 | 11 | 409.592 ms | 163.744 ms | 2.50× | 3.83% |
| [Eight plumes, parallel C++](ERF-DD-FEM-Scaleup.gif) | 256 × 256 | 80 | 31 | 38.441 ms | 7.355 ms | 5.23× | 0.96% |
| [Eight plumes, parallel C++](ERF-DD-FEM-Long.gif) | 256 × 256 | 800 | 11 | 409.592 ms | 86.092 ms | 4.76× | 3.83% |

The serial rows use the paired `full` and `previous` medians in
[`ERF-DD-FEM-Long.json`](ERF-DD-FEM-Long.json) under `short_median_ms`
and `median_online_ms`. Run `long_run.py` with BLAS threads limited to one.
The 80-step parallel row comes from a separate scale-up run with its own
reference time. Both decoders produced identical fields in the long run.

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
  The parallel rows use macOS dispatch for decoding. The comparison
  measures the combined implementation changes.
- Four single-plume trajectories on 48 × 48 grids supplied the basis.
  The eight-plume problem helped select the training distribution.

Maximum relative mass drift was below 8 × 10⁻¹⁶. Mass conservation does
not guarantee positivity. The minimum predicted value at step 800 was
−0.0378. The lowest 4 m accounted for about 81% of the final squared error.

## Additional layouts

We froze the supplied 12-mode basis before testing two new arrangements
on the same 256 × 256 grid. The reflected layout maps each center to
(32 − x, 32 − z) in meters. The paired layout places two plumes at each
of four heights. Both keep the original radii and amplitudes. The table
reports relative L² errors against the full-grid solver at each endpoint.

| Layout | Step 80 | Step 800 |
| --- | ---: | ---: |
| Original, used in selection | 0.96% | 3.83% |
| Reflected | 0.946% | 3.733% |
| Paired | 0.959% | 2.546% |

Run `python validate_layouts.py` from the tracer directory to write
`layouts.json`. [Archived measurements](layouts.json) include each center,
radius, amplitude, the frozen basis checksum and maximum relative mass drift.
Both additional layouts conserved mass to within 10⁻¹² over 801 outputs.

## Reproduce and inspect

See the [setup instructions](../../README.md). From the tracer directory,
run `python demo.py`, `python scaleup.py` and `python long_run.py`.
The scripts write fresh outputs alongside the code. This directory preserves
the measurements shown in the videos.

[Single-plume timings](benchmark.json) · [Regression metrics](metrics.json) ·
[Scale-up measurements](ERF-DD-FEM-Scaleup.json) · [Long-run measurements and frame errors](ERF-DD-FEM-Long.json)
