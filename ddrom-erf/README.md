# Shared local POD for two ERF examples

These standalone DD-LS-ROM examples use 8 × 8 patches and a shared local
POD basis. They reproduce restricted versions of two Energy Research and
Forecasting (ERF) regression problems. You can run them without building ERF.
Timing comparisons use the standalone full-grid solvers in this directory.

## Videos and performance reports

| Example | Watch | Read |
| --- | --- | --- |
| Sheared-wind tracer | [Single plume](tracer/results/ERF-DD-FEM.mp4) · [Eight plumes](tracer/results/ERF-DD-FEM-Scaleup.mp4) · [800 steps](tracer/results/ERF-DD-FEM-Long.mp4) | [Tracer performance](tracer/results/README.md) |
| Advecting isentropic vortex | [Smooth vortices](vortex/results/ERF-DD-FEM-Vortex-Local.mp4) · [Mixed core sizes](vortex/results/ERF-DD-FEM-Vortex-Mixed.mp4) | [Vortex performance](vortex/results/README.md) |

The reports link to the recorded JSON measurements. The tracer benchmark
reconstructs every output. The vortex scaling benchmark returns only the
final state. Speedups are specific to the implementations and hardware used.

## Quick check

From the repository root, use the environment in the [main README](../README.md)
or install NumPy, SciPy and Matplotlib in a Python 3.11 environment.

```bash
python -m pip install numpy "scipy>=1.12" matplotlib
python ddrom-erf/check.py
```

This checks both full-grid solutions against archived ERF data, checks
conservation and compares the tracer ROM with an independent sparse projection.
The fixed-rank smoke tests give approximately 1.90% relative tracer error and
7.75% relative density-deficit error for the narrow vortex. The adaptive
vortex example below includes a higher-rank basis for narrow cores.

Run scripts from the indicated directory. FFmpeg with libx264 is needed for
movies. Plots, movies and JSON reports are written beside the scripts and
ignored by Git. Keep the checkout layout intact so the tracer can import
the [existing POD trainer](../ddrom-ns/ddrom/train/train_pod.py).

## Sheared-wind tracer

From `ddrom-erf/tracer`, run any of the following commands.

| Command | Experiment |
| --- | --- |
| `python benchmark.py` | Compare all 81 states against the sparse projection and time the 64 × 64 case |
| `python demo.py` | Run the single-plume regression, benchmark and render the comparison |
| `python scaleup.py` | Transfer the same basis to eight plumes on a 256 × 256 grid |
| `python long_run.py` | Continue to 800 steps and check mass and error at each step |
| `python pod_study.py` | Compare training distributions and regenerate `wide_pod_12.npy` |

The linear problem has prescribed horizontal wind, periodic horizontal
boundaries and zero vertical transport. The included basis has 11 learned
directions plus a constant added at runtime. Training uses four single-plume
48 × 48 trajectories, combining trace-normalized covariances over 80 and
800 steps with weights 0.95 and 0.05. The projected RK3 map is advanced in
Fourier space across horizontal patches. A macOS C++ decoder is optional
for the large cases. Other platforms use NumPy.

## Advecting isentropic vortex

From `ddrom-erf/vortex`, run `python run.py` for the portable NumPy solver,
fixed-rank comparison and movie. The dry, gravity-free, vertically invariant
model advances density and staggered momenta. Pressure follows the isentropic
equation of state. Relative errors use departures from the uniform background.

The accelerated experiments require macOS, clang++, Accelerate and libdispatch.
Use the following thread settings to reproduce the benchmark configuration.

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python validate_local.py
python mixed_movie.py
```

The first command tests 96-step, shifted, 384-step and mixed-core cases, and
writes `local_validation.json` and `mixed_frames.npz`. The second reads those
frames and renders the moving rank map. The mixed solver selects three
conserved means, 64 smooth modes or 160 sharp modes every four steps.
It shares interface fluxes among patches and uses three-stage Runge–Kutta.

For the larger smooth-vortex timing study, run `python bench_local.py` and
then `python plot_local.py`. The study goes up to 2048 × 2048, requires
several GB of available memory and saves only the final state. It rotates
the order of four solvers over three timed trials after warmup. It includes
initial basis screening and excludes compilation, training and assembly.
The two layouts repeat a smooth cluster at constant or decreasing density.
The mixed-core accuracy experiment uses a separate solver.

The local smooth solver fits 24 nonlinear flux modes at 28 sampled sites.
It offers the original three-stage update and an experimental two-stage
update that uses the previous state after RK3 startup. The latter uses 193
stage evaluations over 96 steps. The fast settings can exceed 1% error over
384 steps. The validation script also tests tighter thresholds and 32 sites.
The training distribution and thresholds were explored on these examples.
Accuracy and speed depend on the flow, hardware and output schedule.

## Reference data and attribution

[ERF revision 42fb830](https://github.com/erf-model/ERF/tree/42fb830f15b2d6f05d0110dfd4cb0678bb81c852/Tests/ERFGoldFiles)
supplied the regression fields in [reference/erf.npz](reference/erf.npz).
The [ERF license](reference/LICENSE.md) applies to these fields. The archive
stores losslessly compressed float64 arrays extracted from the two Level_0
FABs per case, after checking invariance along the omitted coordinate.

* `ScalarAdvectionShearedU` supplies `tracer` (x, z plane of rhoadv_0 at
  step 80) and `tracer_time` from the plotfile header.
* `IsentropicVortexAdvecting` supplies `vortex` (density, x and y velocities,
  and pressure on one x, y plane at step 10).

All larger cases use freshly computed full-grid references. The sampling
and reconstruction code adapts the methods illustrated in
[libROM QDEIM](https://github.com/llnl/libROM/blob/4de362064727a0c00167c2914af9e89f7f127888/lib/hyperreduction/QDEIM.cpp)
and [NM-ROM](https://github.com/llnl/NM-ROM/tree/e53a32ca6a20c6c83be135cba763bfade3a2cd8d/notebooks/1DBurgersEqn/test_DEIM).
