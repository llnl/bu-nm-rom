# Advecting isentropic vortex performance

On the 2048 × 2048 grid, the two-stage DD-FEM solver took **0.506 s for
64 vortices** and **1.214 s for 512 vortices**. The speedups were 13.33×
and 6.23×, respectively. The sparse layout leaves more patches that can
advance just three conserved means.

## Videos

[![Eight moving vortices and the patches that switch between 3 and 64 modes.](ERF-DD-FEM-Vortex-Local.gif)](ERF-DD-FEM-Vortex-Local.mp4)

<details>
<summary>Mixed-core animation and moving rank map</summary>

[![Four sharp and four smooth vortices move across the grid. The rank map tracks patches with 3, 64 or 160 modes.](ERF-DD-FEM-Vortex-Mixed.gif)](ERF-DD-FEM-Vortex-Mixed.mp4)

</details>

- [Eight smooth vortices](ERF-DD-FEM-Vortex-Local.mp4) shows the first row
  of the table. The animation saves all 97 states in a separate run. The
  displayed benchmark returns only the final state.
- [Four sharp and four smooth vortices](ERF-DD-FEM-Vortex-Mixed.mp4) shows
  patches switching among 3, 64 and 160 modes. This separate accuracy test
  reached 0.544% final density-deficit error. The speedups below apply only
  to the smooth-vortex solver.

## Smooth-vortex scaling

Times are medians in seconds over three trials. Both DD-FEM columns use
28 nonlinear flux samples per active patch. The three-stage column uses
the original RK3 integration. The two-stage column uses RK3 for startup
and the previous state thereafter. Error is the final relative L² error
in density deficit for the two-stage solver.

| Grid | Vortices | Full grid | Three stages | Speedup | Two stages | Speedup | Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256² | 8 | 0.2440 | 0.0567 | 4.31× | 0.0397 | 6.14× | 0.801% |
| 512² | 16 | 0.4444 | 0.1370 | 3.24× | 0.1023 | 4.34× | 0.800% |
| 512² | 32 | 0.4814 | 0.1733 | 2.78× | 0.1283 | 3.75× | 0.801% |
| 1024² | 32 | 1.4037 | 0.2902 | 4.84× | 0.2213 | 6.34× | 0.800% |
| 1024² | 128 | 1.7132 | 0.4892 | 3.50× | 0.3634 | 4.71× | 0.801% |
| 2048² | 64 | 6.7394 | 0.6324 | 10.66× | 0.5057 | 13.33× | 0.800% |
| 2048² | 512 | 7.5633 | 1.6404 | 4.61× | 1.2144 | 6.23× | 0.801% |

![Paired speedups at decreasing and constant vortex density](ERF-DD-FEM-Local.png)

The full-grid baseline is the standalone parallel C++ solver with fused
RK updates. All methods advance 96 steps of 0.5 ms. The reduced timings
include initial basis screening. Training, compilation, operator assembly,
plotting and file I/O are excluded. The benchmark rotates execution order
after warmup. It runs on macOS with Accelerate and libdispatch.

These layouts repeat the same eight-vortex cluster along a diagonal or
across the entire domain. The similar errors reflect that construction.
On the shifted test with changed radii and strengths, two-stage density
error was 0.813%. Final relative mass and momentum drift stayed below
3 × 10⁻¹⁶ in the scaling runs.

## Accuracy limits

The fast settings gave 1.25% density-deficit error at 384 steps on the
256² grid. Using 32 samples, a 0.0005 rank threshold and a 0.008 nonlinear
threshold reduced that error to 0.741%. The table does not measure this
tighter configuration. The separate mixed solver achieved 0.423% density
error against the archived 10-step sharp-core ERF regression.

## Reproduce and inspect

Follow the [macOS setup](../../README.md) and run these commands from
the vortex directory. The scaling study requires several GB of memory.

```bash
python bench_local.py
python plot_local.py
python local_movie.py
python validate_local.py
python mixed_movie.py
```

[Individual trials, medians and field errors](local_results.json) ·
[Longer, shifted and mixed-core validation](local_validation.json)
