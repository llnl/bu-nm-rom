# Data-driven finite elements for 1D diffusion

Learn a local basis for the heat equation on a unit interval, assemble copies
of that basis on a long interval, and compare the resulting reduced solve with
continuous piecewise-linear (P1) finite elements. This is a linear POD tutorial
with two analytic endpoint lifts per tile and explicit shared endpoint
coordinates. The accompanying paper develops a nonlinear shared decoder
without interface bases.

## Tutorial video

Walk through local training, POD basis construction, shared-trace assembly,
and the four-solver timing comparison. LLNL release number **LLNL-VIDEO-2027757**.

- [Watch the 1D diffusion tutorial on YouTube](https://youtu.be/FnbBKURQU8k)
- [DD-FEM Tutorials playlist](https://www.youtube.com/playlist?list=PLHydZQ06uUlo)
- [Tutorial video and release notes](https://github.com/llnl/bu-nm-rom/releases/tag/ddrom-diffusion-tutorial)
- [English captions (SRT)](https://github.com/llnl/bu-nm-rom/releases/download/ddrom-diffusion-tutorial/ddfem_heat_tutorial_github.srt)

## Reproduce the rank-8 benchmark

From the repository root, use Python 3.11 and the tutorial's local requirements.

```bash
cd ddrom-diffusion
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python verify.py
.venv/bin/python diffusion.py --output runs/rank8 \
  --tiles 128 --elements 512 --rank 8 --repeats 5
```

Choose a fresh output directory for each run. The benchmark generates 1,464
snapshots from 24 seeded local solves, trains the POD basis, and computes both
global trajectories. The verification script checks the full FEM time step,
compares the DD-FEM equations with a dense assembled solve, and checks that
full local rank recovers the fine-grid trajectory.

Read `runs/rank8/results.json` for `timing_median_seconds`, `online_speedup`,
and `relative_errors`. The JSON also records the individual timed trials,
offline and setup times, training seeds, library versions, and source and
output hashes. To generate figures and GIFs from the saved trajectories, run

```bash
.venv/bin/python visualize.py runs/rank8 --maximum-frames 24
```

## Reproduce the four-solver timing comparison

After installing the requirements above, run this command from `ddrom-diffusion`.
Use a fresh output directory for each run.

```bash
VECLIB_MAXIMUM_THREADS=1 .venv/bin/python benchmark_solvers.py \
  --output runs/solver-comparison --trials 12
```

The [benchmark script](benchmark_solvers.py) regenerates the local solutions and rank-8 POD basis, then compares
full FEM, basic condensed DD-FEM, modal DD-FEM, and prepacked dense DD-FEM.
Every method uses the same initial field, fine grid on $[0,128]$, 1,200 time
steps, and 61 saved full-grid fields. All three DD-FEM methods use the same
local trial space and trace-preserving mass projection.

The benchmark runs two full warmup passes per method, then interleaves 12
trials while rotating and reversing the solver order. It requests one BLAS
thread and records detected thread pools. Each timed trial includes initial
projection for DD-FEM, time stepping, and reconstruction into an in-memory
output array. Local training, POD, solver setup, warmups, numerical checks,
and file writes run outside the timer. The five-trial baseline benchmark
below starts after initial projection.

| Method | Median on Apple Silicon | Speedup vs. full FEM |
| --- | ---: | ---: |
| Full P1 FEM | 389.63 ms | 1.00× |
| Basic condensed DD-FEM | 34.02 ms | 11.45× |
| Modal DD-FEM | 21.56 ms | 18.07× |
| Prepacked dense DD-FEM | 15.32 ms | 25.44× |

The [12-trial result](results/four-solvers.json) records the raw samples, trial order,
input and source hashes, medians and agreement checks with Python 3.11.18,
NumPy 2.4.6 and SciPy 1.17.1 on arm64 macOS with one BLAS thread. Library
paths in the published result use filenames. Each rerun writes its own
`runs/solver-comparison/results.json`. The benchmark
checks agreement between the three DD-FEM trajectories to an absolute nodal
tolerance of $2\times 10^{-10}$. Their peak relative P1 $L^2$ error against
full FEM is about $2.04\times 10^{-7}$ on this problem.

### How the two optimized updates work

Both solvers use the same shared-trace assembly as the basic method. Write
$A=M+\Delta t K$ for the reduced tile operator and use $b$ for its two trace
coordinates and $z$ for the interior coordinates.

- **Modal DD-FEM.** Solve $K_{zz}R=M_{zz}R\Lambda$ once with mass-orthonormal
  eigenvectors. In the rotated coordinates, $A_{zz}$ is diagonal with entries
  $1+\Delta t\lambda_k$. Each time step applies the precomputed reciprocals.
- **Prepacked dense DD-FEM.** At setup, use the factorization of $A_{zz}$ to
  solve $A_{zz}X=M_{z,:}$. Stack $M_{b,:}-A_{bz}X$ over $X$ to form the
  matrix $B$ used by [PrepackedReduced](optimized_solvers.py). One multiply by $B$ gives the condensed trace
  right-hand side and the particular interior solution for each tile. The
  shared-trace solve then provides the temperatures used in interior recovery.

## From local training to the assembled solution

```mermaid
flowchart LR
    A["Train on one unit tile<br/>Vary initial and endpoint temperatures in 24 solves<br/>Fit 8 POD modes to 1,464 zero-endpoint snapshots"]
    B["Assemble 128 tiles<br/>Copy the basis onto each tile<br/>Share one temperature at each internal endpoint"]
    C["Solve each time step<br/>Find 127 endpoint temperatures, recover tile interiors, and reconstruct the field on 65,537 nodes"]
    A --> B --> C
```

1. Solve independent heat problems on one unit tile with varied initial
   profiles and prescribed endpoint histories.
2. Subtract the linear interpolant of the two endpoint temperatures from each
   snapshot. Apply proper orthogonal decomposition (POD) to the resulting
   zero-endpoint fields and keep eight interior modes.
3. Reuse the same local basis on all tiles. Adjacent tiles share one temperature
   coordinate at each common endpoint. Initialize those temperatures from the
   prescribed profile and fit the remaining interior coordinates by mass
   projection.
4. Advance both models with backward Euler. In the reduced model, eliminate
   the local interior coefficients to obtain a tridiagonal system for the
   shared endpoint temperatures. Solve that system, recover the interior
   coefficients, and reconstruct the reduced field on the fine grid at the
   saved times.

## Measured accuracy and speedup

The demonstration solves the heat equation on $[0,128]$ with 128 unit tiles,
512 fine elements per tile, diffusivity $0.03$, and zero temperatures at the
outer ends. Both models take 1,200 backward Euler steps of size $0.002$ to
reach $t=2.4$ and save 61 fields, including the initial field. DD-FEM uses
1,151 free coordinates in place of 65,535 free FEM nodal values.

| Original tutorial measurement | Full FEM | DD-FEM | Speedup |
| --- | ---: | ---: | ---: |
| Online stepping | 245.25 ms | 33.85 ms | 7.24× |
| Online stepping with 61 saved fields | 245.56 ms | 38.91 ms | 6.31× |

The peak relative P1 $L^2$ error against full FEM was $2.04\times10^{-7}$
over the 61 saved fields. The aggregate relative P1 $L^2$ error over the 60
evolved fields was $1.81\times10^{-7}$.

The table reports medians of five trials on Apple Silicon macOS with Python
3.13.5, NumPy 2.3.5, SciPy 1.17.0, and one BLAS thread. Speedup is the ratio
of the full FEM median to the DD-FEM median. The timers cover stepping and,
in the second row, reconstructing the saved fields in memory. Offline
training, operator setup, initial projection, disk writes, and plotting
are outside these timers. A rerun of the same setup measured 5.93× and
5.46×, respectively, with the same reported errors. Use your JSON timing
summary for the speedup on your machine.

`results.npz` stores the full and reduced trajectories, local snapshots,
and POD modes. The visualization command produces `overview.png`,
`full_vs_reduced.gif`, and `interface_zoom.gif`. The frame cap applies only
to the GIFs.

## Solution animations

Both animations show the rank-8 DD-FEM and full FEM temperatures through
$t=2.4$. The lower panel shows the signed difference, DD-FEM minus full FEM,
on its own vertical scale.

### Full domain

![Animated comparison of full FEM and DD-FEM temperatures and their signed difference across all 128 tiles](media/full_vs_reduced.gif)

### Tile interfaces

The close-up covers the first six tiles. Dashed lines mark the tile boundaries.

![Animated close-up of both solutions and their signed difference across the first six tiles](media/interface_zoom.gif)
