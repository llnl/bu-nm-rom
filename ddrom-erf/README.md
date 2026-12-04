# Shared local POD for three ERF-inspired examples

These standalone DD-LS-ROM examples use 8 × 8 patches and a shared local
POD basis. The tracer and vortex cases use Energy Research and Forecasting (ERF)
regression data. The density current uses a separate 2D Boussinesq reference. You can run them without building ERF.
Timing comparisons use the standalone full-grid solvers in this directory.

[Reproduce the published results](#reproduce-the-published-results) · [Reference data](#reference-data-and-attribution)

## Animated previews

Select any animation to open the full-resolution MP4.

### Tracer transport in sheared wind

[![Eight tracer plumes move in sheared wind. The panels compare the full grid, DD-FEM and absolute error.](./tracer/results/ERF-DD-FEM-Scaleup.gif)](./tracer/results/ERF-DD-FEM-Scaleup.mp4)

<details>
<summary>Single plume on the ERF regression grid</summary>

[![A single plume crosses the periodic boundary in the reference and DD-FEM fields, alongside absolute error.](./tracer/results/ERF-DD-FEM.gif)](./tracer/results/ERF-DD-FEM.mp4)

</details>

<details>
<summary>Eight plumes over 800 steps</summary>

[![Eight plumes stretch over 800 steps as the error grows near the lower boundary.](./tracer/results/ERF-DD-FEM-Long.gif)](./tracer/results/ERF-DD-FEM-Long.mp4)

</details>

### Advecting isentropic vortices

[![Four sharp and four smooth vortices move across the grid. The rank map tracks patches with 3, 64 or 160 modes.](./vortex/results/ERF-DD-FEM-Vortex-Mixed.gif)](./vortex/results/ERF-DD-FEM-Vortex-Mixed.mp4)

<details>
<summary>Eight smooth vortices with adaptive rank selection</summary>

[![Eight moving vortices and the patches that switch between 3 and 64 modes.](./vortex/results/ERF-DD-FEM-Vortex-Local.gif)](./vortex/results/ERF-DD-FEM-Vortex-Local.mp4)

</details>

### Density current with adaptive residual sampling

[![Two 12.8 km training runs and a 25.6 km prediction. The patch insets show 64 and 16 residual evaluations.](./density_current/results/Density-Current-Hyper-Grids.gif)](./density_current/results/Density-Current-Hyper-Grids.mp4)

### Density current hitting a wall without retraining

[![The cold current stops short of the right wall during training. In the 25.6 km test, the current hits the wall and rises 5.125 km.](density_current/results/wall/optimized/Wall-impact.gif)](density_current/results/wall/optimized/Wall-impact.mp4)

## Videos and performance reports

| Example | Watch | Read |
| --- | --- | --- |
| Sheared-wind tracer | [Single plume](tracer/results/ERF-DD-FEM.mp4) · [Eight plumes](tracer/results/ERF-DD-FEM-Scaleup.mp4) · [800 steps](tracer/results/ERF-DD-FEM-Long.mp4) | [Tracer performance](tracer/results/README.md) |
| Advecting isentropic vortex | [Smooth vortices](vortex/results/ERF-DD-FEM-Vortex-Local.mp4) · [Mixed core sizes](vortex/results/ERF-DD-FEM-Vortex-Mixed.mp4) | [Vortex performance](vortex/results/README.md) |
| Density current | [Training and prediction](density_current/results/Density-Current-Hyper-Grids.mp4) | [Density-current performance](density_current/results/README.md) |
| Wall impact | [Original RK4](density_current/results/wall/Wall-impact.mp4) · [Optimized](density_current/results/wall/optimized/Wall-impact.mp4) | [Two-domain benchmark](density_current/WALL.md) |

The reports link to the recorded JSON measurements. The tracer benchmark
reconstructs every output. The vortex scaling benchmark returns only the
final state. Speedups are specific to the implementations and hardware used.

## Reproduce the published results

The commands below use a Bash-compatible shell. Run them from the repository
root after cloning. The checkout includes the ERF reference fields and the
trained tracer basis. The vortex and density-current scripts train their own bases. No ERF build,
external data download or GPU is required.

### 1. Get the code and prepare Python

For a fresh checkout, clone the branch containing the examples. If you
already have it, start in the root of that checkout.

```bash
git clone --branch examples/erf-dd-fem https://github.com/llnl/bu-nm-rom.git
cd bu-nm-rom
```

Use the environment in the [main README](../README.md) or create an isolated
environment for these examples. The following versions match the macOS
Apple Silicon environment used to check this guide.

```bash
python3.13 -m venv .venv-erf
source .venv-erf/bin/activate
python -m pip install numpy==2.3.4 scipy==1.16.3 matplotlib==3.10.6
```

In each new shell, activate the environment and set the thread limits
before launching Python. These limit BLAS threads. The native kernels can
still use multiple CPU cores through macOS dispatch.

```bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python ddrom-erf/check.py
```

The portable check runs without FFmpeg or a compiler. Expect both
lines below, with small differences possible from floating-point arithmetic.

```text
Tracer passed. Final relative error 1.898%.
Vortex passed. Fixed-rank density-deficit error 7.752%.
```

The check compares the full-grid solvers with archived ERF fields, checks
conservation and compares the tracer ROM with an independent sparse
projection. The vortex check uses 80 fixed modes for a sharp core. The
adaptive sharp-core result in step 3 uses a different basis.

### 2. Reproduce the tracer measurements and three videos

The tracer moves horizontally in a prescribed sheared wind with periodic
horizontal boundaries and zero vertical transport. The reduced solver
advances a projected RK3 map in Fourier space across horizontal patches.

Install FFmpeg with the libx264 encoder for video output. On macOS with
Homebrew, use `brew install ffmpeg` if needed. Check that the encoder is
available, then run the three experiments in order. If the first command
prints no matching encoder, install an FFmpeg build with libx264 before
running the movie scripts.

```bash
ffmpeg -hide_banner -encoders 2>/dev/null | grep ' libx264 '
python ddrom-erf/tracer/demo.py
python ddrom-erf/tracer/scaleup.py
python ddrom-erf/tracer/long_run.py
```

Look in `ddrom-erf/tracer/`. Each run writes a PNG and MP4 with the stem
shown below. The JSON files contain the timing and error measurements.

| Experiment | Movie stem | JSON files | Final relative L² error | Published online speedup |
| --- | --- | --- | ---: | ---: |
| 64², single plume, 80 steps | `ERF-DD-FEM` | `benchmark.json`, `metrics.json` | 1.90% | 4.48× |
| 256², eight plumes, 80 steps | `ERF-DD-FEM-Scaleup` | `ERF-DD-FEM-Scaleup.json` | 0.96% | 5.23× |
| 256², eight plumes, 800 steps | `ERF-DD-FEM-Long` | `ERF-DD-FEM-Long.json` | 3.83% | 4.76× |

For a timing-only single-plume run, use `python ddrom-erf/tracer/benchmark.py`.
The large cases automatically select a parallel C++ decoder on macOS with
`clang++` and otherwise use NumPy. Check the `backend` field when comparing
times across machines.

**Optional basis regeneration.** Run `python ddrom-erf/tracer/pod_study.py`
before the three experiments to retrain and replace the tracked
`ddrom-erf/tracer/wide_pod_12.npy`. The supplied file already contains the 11 learned
directions. The solver adds a constant mode to conserve mass. Training uses
four 48 × 48 single-plume trajectories and blends trace-normalized
covariances over 80 and 800 steps with weights 0.95 and 0.05. Keep the
repository layout intact for the [shared POD trainer](../ddrom-ns/ddrom/train/train_pod.py).

### 3. Reproduce the vortex validation and mixed-core video

The dry, gravity-free, vertically invariant solver advances density and
staggered momenta. It derives pressure from the isentropic equation of state.
Errors are relative to departures from the uniform background.

The accelerated vortex experiments require macOS, Apple Clang, Accelerate
and libdispatch. If `clang++ --version` fails on macOS, run
`xcode-select --install` and finish installing the Command Line Tools.
On other platforms, `python ddrom-erf/vortex/run.py` runs the portable
fixed-rank comparison and renders a separate movie with FFmpeg.

```bash
clang++ --version
python ddrom-erf/vortex/validate_local.py
python ddrom-erf/vortex/mixed_movie.py
```

In `ddrom-erf/vortex/`, validation writes `local_validation.json` and
`mixed_frames.npz`. The movie script reads those frames and produces
`ERF-DD-FEM-Vortex-Mixed.mp4` and its PNG preview. This demonstration
chooses 3, 64 or 160 modes per patch every four steps.

| Validation case | Settings | Expected final density-deficit error |
| --- | --- | ---: |
| `archive` | Sharp vortex, 10 steps against ERF | 0.423% |
| `mixed` | Four sharp and four smooth vortices, 96 steps | 0.544% |
| `original` | Smooth vortices, 96 steps, `history=true` | 0.801% |
| `long` | 384 steps, `history=true`, 28 samples | 1.25% |
| `long` | 384 steps, `history=true`, 32 samples, `cutoff=0.0005`, `tol=0.008` | 0.741% |

### 4. Reproduce the vortex scaling plot and smooth-core video

The full sweep needs several GB of available memory. Let all seven cases
finish before plotting. Run the benchmark without other heavy workloads.

```bash
python ddrom-erf/vortex/bench_local.py
python ddrom-erf/vortex/plot_local.py
python ddrom-erf/vortex/local_movie.py
```

The outputs in `ddrom-erf/vortex/` are `local_results.json`,
`ERF-DD-FEM-Local.png`, `ERF-DD-FEM-Vortex-Local.mp4` and its PNG preview.
For just the 256² smooth-core movie, run
`python ddrom-erf/vortex/local_movie.py` alone. It uses
local timing data when available and falls back to the published JSON
when the local file is absent. Rendering alone does not measure speedup.

All scaling cases use 96 steps and save only the final field. The smooth
solver fits 24 nonlinear flux modes at 28 sites per active patch.
`local_rk3` uses three stages. `local_history` uses three stages for startup
and two thereafter. The published 2048² speedups for 64 and 512 vortices
were 10.66× and 4.61× with three stages, and 13.33× and 6.23× with the
history method. These measurements apply to the smooth layouts. The
mixed-core video in step 3 is a separate accuracy experiment.

### 5. Reproduce the density current and sample locations

Use macOS with Apple Clang and Accelerate for the native benchmark. The
training and FP64 reference in `prepare.py` only need NumPy and SciPy.
Run from the repository root with the thread limits in step 1.

```bash
python ddrom-erf/density_current/prepare.py
python ddrom-erf/density_current/verify.py
python ddrom-erf/density_current/benchmark.py
python ddrom-erf/density_current/movie.py
```

Training and reference arrays take about 150 MiB. The benchmark also writes
`prediction.npy`, `mask.npy` and `results.json` next to the scripts.
The movie reads these local measurements and writes
`Density-Current-Hyper-Grids.mp4` and three PNGs. Use `--still` to skip FFmpeg.

The [published run](density_current/results/README.md) reached 0.0620%
final relative error and ran 2.64× faster than the FP32 full grid. The
full-order solver on active patches was faster still. Compare your
`sampled_dd` and `single_dense_full` median times in `results.json`.
Divide the full-grid median by the sampled median for the speedup.

#### Wall impact without retraining

After `prepare.py`, reuse the same local bases for both wall tests. Neither training front reached the right wall. The tests run to 1,200 s on the 12.8 km domain and 2,100 s on the 25.6 km domain.

```bash
python ddrom-erf/density_current/wall.py --optimized
python ddrom-erf/density_current/verify_wall.py
python ddrom-erf/density_current/wall_movie.py --optimized
```

See the [wall-impact report](density_current/WALL.md) for the original RK4 commands, timing comparisons and error histories. Generated files go to `density_current/wall_output/` under `ddrom-erf/`.

### 6. Compare tracer and vortex runs with the published measurements

Fresh outputs live beside the scripts. Each `results/` subdirectory
preserves the published files. After steps 2–4, run this from the repository
root to print local and published values side by side.

```bash
python - <<'PY'
import json
from pathlib import Path

root = Path("ddrom-erf")
def measurements(subdir):
    tracer = root / "tracer" / subdir
    vortex = root / "vortex" / subdir
    single = json.loads((tracer / "benchmark.json").read_text())
    yield "Single plume", single["relative_final_error"], single["online_speedup_vs_full"]
    for case in ("Scaleup", "Long"):
        row = json.loads((tracer / f"ERF-DD-FEM-{case}.json").read_text())
        yield case, row["final_error"], row["speedup"]
    validation = json.loads((vortex / "local_validation.json").read_text())
    mixed = next(row for row in validation if row["case"] == "mixed")
    yield "Mixed vortices", mixed["errors"]["density"], None
    rows = json.loads((vortex / "local_results.json").read_text())
    assert len(rows) == 7, "Wait for the scaling sweep to finish"
    for row in rows:
        name = f"{row['grid']}², {row['vortices']} vortices"
        yield name, row["final_errors"]["local_history"]["density"], row["speedup"]["local_history"]

print("Case                      Error (local / published)    Speedup (local / published)")
for local, published in zip(measurements(""), measurements("results"), strict=True):
    name, error, speed = local
    assert name == published[0]
    ratio = "untimed" if speed is None else f"{speed:.2f}x / {published[2]:.2f}x"
    print(f"{name:26} {error:.3%} / {published[1]:.3%}             {ratio}")
PY
```

Compare errors and conservation first. For the tracer, inspect
`relative_mass_drift` in `benchmark.json` and `mass_drift` in the two
larger runs. For the vortex, inspect `relative_drift` in `local_results.json`.
The published runs conserved mass to roundoff. JSON errors are fractions, so
0.008 means 0.8%. Timing varies with hardware and system load. Tracer
times are in milliseconds and include every reconstruction. Vortex times
are in seconds and include initial basis screening. Both exclude training,
assembly and rendering. See the [tracer report](tracer/results/README.md)
and [vortex report](vortex/results/README.md) for trial counts, baselines
and limitations.

### Rebuild the animated previews

From the repository root, run `bash ddrom-erf/preview.sh` with FFmpeg on
your path. It converts the seven preview videos under `results/`
into looping 896 × 504 GIFs at 8 frames per second. The script replaces
the tracked GIFs and leaves the source videos unchanged.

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
