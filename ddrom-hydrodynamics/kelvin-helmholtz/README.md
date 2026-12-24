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

## Accuracy and speed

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

The two packaged checkpoints are sufficient for the four-configuration rerun. The larger archived sweeps also used additional frozen checkpoints. Their measurements and configuration metadata are included for plotting and comparison.

### Repeat a case from the extended comparison

The [configuration ledger](results/repeat_configurations.json) records the competing coarse solvers, the frozen DD-FEM witnesses, and their checkpoint hashes. Use `repeat_case.py` to run any listed case with the same outputs and time horizon. It keeps the first trajectory and records one online timing for each repeat with its median and range.

```bash
python repeat_case.py --width 4 --case fine_fem --output fine-1x4
python repeat_case.py --width 4 --case pod_n36_m6_r24_k48_s2 --output fast-pod-1x4
python score.py --reference fine-1x4/trial-01 --candidate fast-pod-1x4/trial-01 --output fast-pod-1x4-scores.json
```
