# Periodic Kelvin–Helmholtz instability with DD-FEM

This example solves the **nonlinear**, constant-density incompressible Navier–Stokes equations in two dimensions. A transverse perturbation of two shear layers rolls up into vortices. Both directions are periodic, the viscosity is 0.0002, and pressure has a mean-zero gauge. The state-dependent convection term makes the PDE nonlinear. The implementation uses a linear saddle solve at each time step with explicit skew-symmetric convection.

## From local training to the global solve

![Periodic unit-square donors supply velocity crops to train frozen tile models. The models couple through shared traces on 1×4 and 1×8 domains and reconstruct the vorticity at t=6.](results/workflow.png)

1. **Generate local snapshots.** Eight independent periodic `1 × 1` donors use the same FEM physics as the online solve. Their shear thickness, vertical shift, perturbation amplitude, and perturbation phases and harmonics vary. On each crop, subtract the initial field and a constrained lift of the boundary increment to obtain zero-trace interior velocity increments. The training panel displays their curl to show the local structure. The snapshots contain both velocity components. [Donor parameters and POD provenance](fixtures/summary.json)
2. **Freeze tile representations.** Use a mass-weighted constrained POD basis on `6 × 6` cells. The autoencoder uses a fixed FEM mass encoder and a sparse, 16-unit tanh hidden layer in a residual decoder. It adds a 12-mode interior correction that preserves the trace and weak divergence and leaves the fixed-test mass and viscous updates unchanged. The benchmark uses 40 learned coordinates and three analytic coordinates per tile for both models. The autoencoder met its recorded full-training-gradient tolerance. [POD checkpoint](fixtures/basis.npz) · [Autoencoder checkpoint](fixtures/model.npz) · [Autoencoder provenance](fixtures/model.json)
3. **Assemble and solve.** Reuse the frozen artifacts on `10 × 40` and `10 × 80` tile grids (rows × columns). On every interface, identify the neighboring P2 velocity and P1 pressure trace degrees of freedom, including the periodic seam. The constrained tile lift and interior modes satisfy interior pressure moments, leaving the pressure multipliers on the skeleton. Start from the full FEM projection of the online initial condition and advance the velocity increment. Fourier transformation separates the periodic assembly into independent blocks. In each block, diagonalize the mass and viscous pair in the pressure nullspace, advance the modal velocity, and recover the pressure trace. Invert the transform to obtain the tile coordinates and shared velocity. The curl of the reconstructed global P2 velocity gives vorticity. The full FEM solver uses periodic modal saddle factors on its cell lattice.

The full FEM and DD-FEM solvers use Taylor–Hood P2/P1 elements on a rectangular grid split into triangles. An IMEX backward Euler step starts the time integration, followed by IMEX BDF2. Native C kernels accelerate exact degree-five convection and the modal update. A convection stride of three in the compact benchmark extrapolates the convective load between evaluations after startup. The plotted runs use full spatial quadrature.

### Fast configurations

![The fast configuration transfers a periodic donor to a 36-cell-per-unit grid, learns a shared local tile, assembles larger periodic domains, and reconstructs vorticity at t=6.](results/workflow_fast.png)

The fastest coarse FEM case motivates a separate low-resolution setting. Transfer the same eight donor fields to a `36 × 36` grid and extract 34,560 constrained velocity crops on `6 × 6` tiles. Both fast DD-FEM models use 24 learned and three analytic coordinates per tile. The autoencoder adds a four-unit sparse tanh decoder with a 12-mode correction. Both use a convection stride of two and 48 steps per saved frame. These settings trade fine vortex structure for runtime. [Fast POD training record](fixtures/pareto/e4585fc4f8f2/summary.json) · [Fast autoencoder training record](fixtures/pareto/1295e34eb923/model.json)

The 1 × 4 and 1 × 8 domains are held out of all donor fits. The timing campaign reuses them as development benchmarks for selecting online operating points.

## Accuracy and speed

### Repeated comparison through `t = 6`

Use the median of two fine FEM timings per width as the speedup reference. Both fine meshes use 128 rectangular cells per unit length, with each cell split into two triangles. Their median online times were 653.78 s on `1 × 4` and 1,301.79 s on `1 × 8`. Every candidate advances through the same time horizon with 121 common output times. The errors use the fine FEM fields on the common refinement of the two meshes.

These runs use one numerical thread per solver on an Apple M4 Max MacBook Pro running arm64 macOS. The fastest comparisons were timed in sequential interleaved order. The longer comparisons were timed in batches of up to three independent solver processes. The timers include time stepping, reconstruction, diagnostics, and copying the saved fields. Training, solver setup, file serialization, and scoring are excluded. On `1 × 4`, full FEM saves the pressure field and DD-FEM saves the pressure trace. On `1 × 8`, both methods retain only velocity fields and pressure diagnostics. The comparison metrics use velocity and vorticity.

**1 × 4 periodic domain**

![Repeated space–time velocity and vorticity Pareto fronts for the 1×4 domain.](results/repeated/1x4/pareto.png)

[Repeated timing samples](results/repeated/1x4/repeated_timings.json) · [Gate inputs](results/repeated/1x4/points.csv) · [Timing-range witnesses](results/repeated/1x4/range_matches.csv)

**1 × 8 periodic domain**

![Repeated space–time velocity and vorticity Pareto fronts for the 1×8 domain.](results/repeated/1x8/pareto.png)

[Repeated timing samples](results/repeated/1x8/repeated_timings.json) · [Gate inputs](results/repeated/1x8/points.csv) · [Timing-range witnesses](results/repeated/1x8/range_matches.csv)

The repeated campaign includes all 27 coarse FEM configurations and 22 selected DD-FEM configurations across the two domains. For every coarse FEM point on a measured front, both DD-FEM families contain a case with strictly lower error whose slower timing repeat is still faster than the coarse FEM case's faster repeat. The checks cover space–time and peak errors for velocity and vorticity.

The `36`-cell DD-FEM configurations improve the fast endpoint of both fronts. The same pre-trained model for each family is reused on both widths.

| Domain | Method | Median online time | Space–time vorticity error | Fine FEM speedup |
| --- | --- | ---: | ---: | ---: |
| 1 × 4 | Coarse FEM, 24 cells per unit length | 3.244 s | 217.209% | 201.54× |
| 1 × 4 | POD DD-FEM, rank 24 | 1.712 s | 94.370% | 381.91× |
| 1 × 4 | Autoencoder DD-FEM, latent size 24 | 1.886 s | 94.448% | 346.62× |
| 1 × 8 | Coarse FEM, 24 cells per unit length | 5.827 s | 217.086% | 223.43× |
| 1 × 8 | POD DD-FEM, rank 24 | 3.383 s | 93.536% | 384.79× |
| 1 × 8 | Autoencoder DD-FEM, latent size 24 | 3.623 s | 93.608% | 359.27× |

For the high-accuracy comparison, the rank-64 POD basis on a 128-cell-per-unit grid gives 0.349% space–time vorticity error at both widths. Its median online times are 97.63 s and 200.85 s. The 96-cell coarse FEM runs take 169.55 s and 354.96 s at about 1.54% vorticity error.

### Original single-run sweep

Straight segments connect the nondominated points within each family. Faint markers show the other completed measurements. Width adds columns and keeps the physical height at one. Each width uses the corresponding fine FEM solution through `t = 6` as the reference for **both** error and speedup.

**1 × 4 periodic domain**

![Space–time velocity and vorticity error versus fine-FEM speedup for 1×4.](results/1x4/pareto.png)

**1 × 8 periodic domain**

![Space–time velocity and vorticity error versus fine-FEM speedup for 1×8.](results/1x8/pareto.png)

The archived sweeps vary coarse resolution and time step, and the DD-FEM sweeps vary patch size, POD rank or autoencoder latent size, time step and convection stride. The autoencoder sweep also varies its decoder activation, width and sparsity pattern. Case IDs join the error and timing tables to mesh, partition, rank, protocol and checkpoint hashes.

In the original sweep, the coarse FEM configuration with 24 cells per unit length was the fastest measurement at both widths. The archived fronts retain this endpoint.

| Domain | Fine reference cells, rows × columns | Fine online time | Case data |
| --- | ---: | ---: | --- |
| 1 × 4 | 128 × 512 | 692.40 s | [Scores](results/1x4/scores.csv) · [Configurations](results/1x4/benchmark.json) |
| 1 × 8 | 128 × 1024 | 1,164.32 s | [Scores](results/1x8/scores.csv) · [Configurations](results/1x8/benchmark.json) |

Use the compact four-configuration rerun below to reproduce these particular comparisons from the two supplied checkpoints.

| Domain | Method | Space–time vorticity error | Fine FEM speedup |
| --- | --- | ---: | ---: |
| 1 × 4 | Coarse FEM, 72 cells per unit length | 4.502% | 9.81× |
| 1 × 4 | POD DD-FEM, rank 40 | 4.507% | 93.17× |
| 1 × 4 | Autoencoder DD-FEM, latent size 40 | 4.506% | 69.60× |
| 1 × 8 | Coarse FEM, 72 cells per unit length | 4.499% | 8.23× |
| 1 × 8 | POD DD-FEM, rank 40 | 4.507% | 77.71× |
| 1 × 8 | Autoencoder DD-FEM, latent size 40 | 4.507% | 76.20× |

The spatial error integrates the difference of the finite-element fields on their common refinement. For each field, the space–time error is the square root of the ratio of trapezoidal integrals of squared error and reference norms over the 121 common output times. The peak metric in the CSV uses the largest spatial error norm divided by the largest reference norm.

Speedup is fine FEM online time divided by candidate online time. Online time includes time stepping, reconstruction, and saved diagnostics. Donor generation, training, setup, serialization, and scoring are excluded. The archived points are individual single-thread measurements on arm64 macOS, with field outputs every 0.05 time units. The 1 × 4 campaign retained full FEM pressure or reduced pressure traces alongside velocity. The 1 × 8 campaign retained velocity and pressure diagnostics. Use the repeated timing command to measure the spread on another machine.

## Reproduce the comparison

Use Python 3.11 or later and a C99 compiler such as Clang or GCC. The standalone scripts compile the native kernels in temporary directories. To select a compiler, set `CC` before running.

```bash
cd ddrom-hydrodynamics/kelvin-helmholtz
python -m pip install -r requirements.txt
python verify.py --width 8 --learned --output verification.json
python score.py --self-check
```

The verifier compares the complete-space DD-FEM rollout with an independently assembled sparse saddle solve. It also checks the supplied POD and autoencoder against the local mass, stiffness, convection, trace pressure and weak-divergence contracts. The scoring check verifies manufactured cross-mesh velocity and vorticity norms.

Run a short four-solver comparison first. This uses the production configurations and a reduced time horizon.

```bash
python benchmark.py --width 4 --T 0.05 --repeats 2 --output smoke-1x4
```

For the full time horizon, the benchmark uses fine FEM with a step of 0.0002, coarse FEM with 0.0004, and both DD-FEMs with a step of 0.05/96 and a convection stride of three. The fine solve alone took about 12 and 19 minutes per repeat in the archived campaigns at widths four and eight respectively. The width-eight saved trajectories require multiple gigabytes of free space.

```bash
python benchmark.py --width 4 --repeats 3 --output rerun-1x4
python benchmark.py --width 8 --repeats 3 --output rerun-1x8
```

`timings.json` contains the online samples, median, range and median-based speedup. `scores.json` compares the first trial's fields. Its speedup refers to the first trial. The first trial's four trajectories are retained. Individual cases can also be run with [`solve.py --help`](solve.py) and scored with [`score.py --help`](score.py).

To regenerate the archived figures from the measured tables, run the following. Add `--metric peak` and choose a new output path for the peak-error plots.

```bash
python plot_pareto.py --scores results/1x4/scores.csv --output pareto-1x4.png
python plot_pareto.py --scores results/1x8/scores.csv --output pareto-1x8.png
```

The two rank-40 checkpoints reproduce the four-configuration benchmark. The archived sweeps also used additional frozen checkpoints. Their measurements and configuration metadata are included for plotting and comparison.

### Repeat a case from the extended comparison

The [configuration ledger](results/repeat_configurations.json) records the competing coarse solvers, the frozen DD-FEM witnesses, and their checkpoint hashes. Use `repeat_case.py` to run any listed case with the same outputs and time horizon. It keeps the first trajectory and records one online timing for each repeat with its median and range.

```bash
python repeat_case.py --width 4 --case fine_fem --output fine-1x4
python repeat_case.py --width 4 --case pod_n36_m6_r24_k48_s2 --output fast-pod-1x4
python score.py --reference fine-1x4/trial-01 --candidate fast-pod-1x4/trial-01 --output fast-pod-1x4-scores.json
```

The case command runs its repeats sequentially and measures the timings under the reader's local load. Use the recorded scores to regenerate the published figures.

```bash
python plot_pareto.py --scores results/repeated/1x4/scores.csv --output repeated-1x4.png
python plot_pareto.py --scores results/repeated/1x8/scores.csv --output repeated-1x8.png
```
