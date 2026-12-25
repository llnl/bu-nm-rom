# Rayleigh–Taylor instability with DD-FEM

This example solves **nonlinear** incompressible miscible Boussinesq flow in two dimensions. A displaced concentration interface develops rising light-fluid bubbles and falling heavy-fluid spikes. The height is one and the width is four. The sides are periodic, velocity satisfies no slip at the horizontal walls, and concentration has zero normal wall flux. The kinematic viscosity and scalar diffusivity are both `0.001`, reduced gravity is `1`, and the initial interface thickness parameter is `0.04`. Explicit momentum and concentration advection make the equations nonlinear. The implicit substep is a linear saddle solve.

## From local training to the global solve

![A unit-square Rayleigh–Taylor donor supplies a 4×4-cell training crop. The corresponding tile is highlighted in an 18×72 assembly on a 1×4 domain. The last panel shows the benchmark's terminal heavy-fluid fraction.](results/rt_4x4_workflow.png)

1. **Generate local snapshots.** The `1 × 1` donors use the same physics and boundary conditions as the online solve. Their initial interface displacements, phases, and vertical offsets vary. Train on eight independent parents and hold out two validation and two test parents before cropping. On each crop, subtract the donor's initial velocity and concentration and remove the constrained lift of their boundary increments. The remaining increments have zero values along the crop boundary. The training panel displays the curl of the velocity increment to show its local rotation. The stored training vectors contain the two velocity components and the concentration increment.
2. **Freeze the tile representations.** Use a joint finite-element mass inner product for POD, and add three analytic interior directions. The high-accuracy autoencoder uses a fixed mass encoder and a half-sparse three-unit rational hidden layer with a single nonlinear correction direction. Its decoder increment vanishes on the tile trace and satisfies the pressure and projected mass constraints. The projected nonlinear diffusion term is evaluated explicitly in the high-accuracy time integrator. The frozen rank-94 decoder met its full-training-gradient tolerance after 546 optimizer updates.
3. **Assemble and solve.** Match neighboring P2 velocity traces, P1 concentration traces, and P1 pressure nodes, including across the periodic seam. The constrained lift and interior basis satisfy the interior pressure moments. Static condensation removes the tile interiors from the global system. Solve the shared traces, recover each tile's interior coordinates by back substitution, and reconstruct the global velocity and concentration from the prescribed initial fields and the computed increments. The pressure gauge fixes the additive constant. Vorticity is the curl of the reconstructed velocity.

The benchmark uses triangular Taylor–Hood P2/P1 velocity and pressure elements with P1 concentration. The coarse FEM and basic reduced variants use IMEX Euler startup and IMEX BDF2. High-accuracy reduced points use a variable-step IMEX BDF2/BDF3 blend and periodic Fourier trace factors. The native degree-five and exact Dunavant orbit kernels evaluate the full spatial quadrature in the reported implementations.

### Rayleigh–Taylor roll-up

The animation compares fine FEM with the confirmed rank-90 POD DD-FEM run on the same `72 × 288` mesh through `t = 6`. The POD basis uses `4 × 4`-cell patches, 90 learned coordinates, and three analytic coordinates per patch. It reached **0.001191% space–time vorticity error** and **0.000437% concentration error** at **57.84× online speedup** on one thread. Both panels show the heavy-fluid fraction on a common scale every `0.2` time units. [Animation inputs and benchmark provenance](results/pod-rank90/summary.json) · [Reproduce the animation](#render-the-animation)

![Animated Rayleigh–Taylor roll-up on the 1×4 domain. Fine FEM is above rank-90 POD DD-FEM on the same 72×288 mesh. Both show heavy-fluid fraction from t=0 to t=6.](results/rt_rollup.gif)

### Compact POD configuration

The low-cost sweep varies the base mesh from 20 to 32 cells per unit length, the tile width, the POD rank, and the number of steps per saved interval. The compact solve uses donors with `24 × 24` cells and an `8 × 8`-cell tile. The POD fit uses 8,640 training snapshots and retains 64 learned coordinates plus three analytic directions out of 450 admissible local interior directions. The resulting 36 tiles form a `3 × 12` array (rows × columns) on a `24 × 96` base mesh. Each online step uses exact degree-five weak loads and an ordered sparse solve on the condensed interface system. The online time step is `0.01`.

![A training donor on a 24×24 mesh supplies an 8×8-cell crop. The global POD solve assembles 36 tiles and reconstructs heavy-fluid fraction at t=6.](results/rt_fast_workflow.png)

## Accuracy and speed

Every case uses the same target initial perturbation, 61 output times from `t = 0` to `t = 6`, and the same fine `72 × 288` full FEM trajectory with `Δt = 0.000625`. Mesh sizes are rows × columns. Width adds columns at fixed physical height. The online `1 × 4` domain was held out of all donor fits and is used as the development benchmark for choosing an online configuration.

![1×4 Rayleigh–Taylor Pareto fronts for velocity, vorticity and concentration from coarse FEM, POD DD-FEM and autoencoder DD-FEM.](results/rt_1x4_pareto_all.png)

The relative space–time L² errors integrate the finite-element field differences on the common refinement of both meshes and use trapezoidal time integration over the saved frames. Speedup is the `749.7449 s` archived fine FEM online time divided by the measured online time. The online timer includes time stepping, reconstruction and the common sampled outputs. Donor generation, model fitting, assembly and factor setup, serialization, and scoring are separate. Results use one numerical thread per solver on arm64 macOS. Earlier screening batches allowed up to three solver processes. The compact repeat campaign runs one solver at a time. The frontier curves connect nondominated points within each method family with straight segments. [Front points](results/front_cases.csv) · [Completed and failed configurations](results/all_cases.csv)

The archived high-accuracy operating points use `4 × 4` patches on the `72 × 288` base mesh. The table reports the slower of two quiet-window replays for each configuration.

| Method | Learned coordinates per tile | Online time | Fine FEM speedup | Space–time vorticity error |
| --- | ---: | ---: | ---: | ---: |
| POD DD-FEM | 90 | 12.9614 s | 57.84× | 0.00119136% |
| Autoencoder DD-FEM | 94 | 13.3170 s | 56.30× | 0.00414130% |

The compact comparison retains both coarse FEM endpoints at `16 × 64` and `20 × 80` with `Δt = 0.005`. Each online time below is the median of three alternating one-thread replays. Both POD configurations used the same degree-five weak-load implementation as one of the coarse controls and also beat the fastest coarse medians, which used Dunavant orbit reuse. The full-front checker found that POD strictly improves time and error for all 14 coarse frontier points in all three fields. [Endpoint results](results/results.md) · [Timing samples](results/timing_replays.csv) · [Gate inputs](results/preflight_points.csv) · [Gate witnesses](results/preflight_witnesses.csv)

| Case | Online median | Velocity error | Vorticity error | Concentration error |
| --- | ---: | ---: | ---: | ---: |
| Coarse FEM, 16 × 64 | 1.4623 s | 44.7829% | 61.0124% | 29.4393% |
| Coarse FEM, 20 × 80 | 2.4100 s | 30.5829% | 44.4016% | 20.8412% |
| POD, 20 × 80, 5 × 5 patches, rank 32 | **0.6478 s** | 28.4684% | 42.4293% | 20.4644% |
| POD, 24 × 96, 8 × 8 patches, rank 64 | 0.7547 s | **20.6555%** | **32.6750%** | **14.8855%** |

## Reproduce the comparison

Use Python 3.11 or later and a C compiler such as Clang or GCC. Set `CC` to select the compiler. Run commands from the example directory and use fresh output paths.

```bash
cd ddrom-hydrodynamics/rayleigh-taylor
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python run.py --help
```

For a fresh fit of the `8 × 8` POD tile, run the unit-square donors, fit the local basis, and reuse that basis on the larger target. The donor and online steps are selected independently.

```bash
python run.py donors --n 24 --dt 0.0025 --seed 2651054 --workers 1 --output work/donors
python run.py train --manifest work/donors/manifest.json --family pod --tile 8 --rank 64 --output work/pod
python run.py dd --model work/pod --family pod --dt 0.01 --loads degree5 --trace ordered --output work/pod-online
```

To replay the measured compact POD solutions from their frozen checkpoints, use the commands below. The second model uses independent `20 × 20` donors with seed `2651050` and donor step `0.0025`. It assembles 64 tiles in a `4 × 16` array. The included autoencoder checkpoint comes from independent `48 × 48` unit-square donors. Its width-12 rational decoder met the projected-gradient tolerance after 1,933 optimizer updates. [Fastest POD manifest](models/fastest-pod/model.json) · [Autoencoder manifest](models/compact-autoencoder/model.json)

```bash
python run.py dd --model models/compact-pod --dt 0.01 --loads degree5 --trace ordered --output work/pod24-frozen
python run.py dd --model models/fastest-pod --dt 0.01 --loads degree5 --trace ordered --output work/pod20-frozen
python run.py dd --model models/compact-autoencoder --family autoencoder --dt 0.005 --trace sparse --output work/ae48-frozen
```

Use the same degree-five weak loads for the two full FEM controls. The `numpy` and `orbit` load options support timing separately with the original and optimized load implementations.

```bash
python run.py fem --n 16 --dt 0.005 --loads degree5 --output work/coarse16
python run.py fem --n 20 --dt 0.005 --loads degree5 --output work/coarse20
python run.py fem --n 16 --dt 0.005 --loads orbit --output work/coarse16-orbit
python run.py fem --n 20 --dt 0.005 --loads orbit --output work/coarse20-orbit
```

Score a saved solution with the common fine reference. The compact solver paths above use the portable Euler/BDF2 driver. The high-accuracy blend results are supplied as archived measurements in the case tables.

```bash
python run.py fem --n 72 --dt 0.000625 --family fine_fem --output work/fine
python run.py score --reference work/fine --candidate work/pod-online --output work/pod-score.json
python run.py score --reference work/fine --candidate work/coarse16 --output work/coarse16-score.json
python run.py score --reference work/fine --candidate work/coarse20 --output work/coarse20-score.json
```

The fine reference took about 12.5 minutes in the archived campaign. Archive sizes depend on mesh resolution and output dtype.

### Render the animation

After generating `work/fine`, render the GIF using the included rank-90 POD concentration snapshots. The snapshot file contains the 31 animation frames extracted losslessly from a replay that matched the benchmark trajectory checksum. Both inputs use their adjacent `summary.json` files for validation.

```bash
python render_comparison.py --fine work/fine/trajectory.npz \
    --pod results/pod-rank90/trajectory.npz --output work/rt_rollup.gif
```
