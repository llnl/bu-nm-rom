# Pulsatile flow through three bifurcations

Can a library of three local models predict a new 2D network? Five straight
vessels, two curved segments and three T-junctions connect one pressure-driven
inlet to four outlets. The components use local coordinates, so one learned
model serves several positions and rotations.

[Local training](#local-simulations-used-for-pod) · [Network video](results/wave.mp4) · [Still frame](results/preview.png) · [Measurements](results/results.json)

[![Full and reduced speed, velocity error and vorticity](results/preview.png)](results/wave.mp4)

Both speed panels share a scale. The third panel shows the magnitude of the
velocity difference at triangle centroids. The fourth shows signed vorticity
from the reduced velocity gradient, clipped at ±3 for display. The trace
averages pressure near the center of the first fork. The animation covers the
last two of three cycles. Every frame comes from a computed state.

## Local simulations used for POD

**34 small full FEM simulations supplied 1,216 velocity snapshots.** We
trained a separate proper orthogonal decomposition (POD) basis for each
shape and reused those three bases at ten positions in the network. The
network solution supplied no training snapshots. We used the network
benchmark to explore how many modes to retain.

[Watch both training stages (MP4)](results/training.mp4) · [Training code](reduced.py) · [Replay script](training_video.py)

| Component | Isolated runs | Extended runs | Snapshots | Interior POD modes | Q-DEIM samples per copy | Network copies |
|---|---:|---:|---:|---:|---:|---:|
| Straight vessel | 8 | 0 | 272 | 25 | 48 | 5 |
| Bend | 8 | 5 | 472 | 40 | 84 | 2 |
| Bifurcation | 8 | 5 | 472 | 55 | 105 | 3 |

### 1. Simulate each shape independently

[![Velocity fields and inlet flow histories in three isolated training simulations](results/training-isolated.png)](results/training.mp4)

[Still image of the isolated components](results/training-isolated.png)

Each shape has eight independent inlet and outlet loading histories. The
first four runs use the reference geometry. The last four vary vessel width
and, where applicable, bend amplitude or the angle of the fork branches.
Each run starts from rest and saves 34 velocity fields at steps 1, 4, …, 100.
That gives **8 × 34 = 272 snapshots per shape**.

The animation shows straight-vessel run 3, bend run 2 and fork run 3.
Color represents speed at triangle centroids, arrows show flow direction,
and the plots track flow integrated across each inlet. The three simulations
have independent loads and share the same speed scale.

### 2. Let the flow develop before extracting snapshots

[![Full extended domains alongside the central bend and fork retained for POD](results/training-extended.png)](results/training.mp4)

[Still image of the extended domains](results/training-extended.png)

A bend or fork in the network receives a velocity profile that has already
developed upstream. To capture those profiles, we added straight extensions
and ran five more simulations for each of these two shapes. The animation
shows the fifth run of each. The fork is rotated for display.

**Orange lines mark the cuts.** The left panels show the entire local solve.
The right panels show exactly which region contributes velocity data to POD.
The extensions are discarded. Saving steps 3, 6, …, 120 adds **5 × 40 = 200
snapshots** to each of the bend and fork training sets.

### 3. Reuse the three bases in the network

Each copy has its own modal coefficients. Five straight vessels, two bends
and three forks therefore contribute **5 × 25 + 2 × 40 + 3 × 55 = 370**
interior unknowns. Adding 448 shared velocity unknowns at the openings and
ten mean pressures gives **828 global unknowns**. The [assembly description](#from-local-flow-data-to-a-global-solve)
explains how these enforce flow conservation.

## From local training to the global solve

```mermaid
flowchart LR
    A["Pulse isolated tubes, bends and forks<br/>Retain central velocity snapshots<br/>Fit one interior POD basis per shape"]
    B["Rotate ten components into the network<br/>At a joined port both components use<br/>the same global velocity coordinates"]
    C["Solve 828 unknowns including port velocities,<br/>interior coefficients and ten mean pressures<br/>Recover velocity, pressure and vorticity"]
    A --> B --> C
```

## Matched benchmark

| Measure | Full FEM | Hyper-reduced DD-FEM |
|---|---:|---:|
| Global unknowns | 62,624 | 828 |
| Median online time | 2.2264 s | 0.05942 s |
| Speedup | 1× | 37.47× |
| Relative velocity error | Reference | 0.772% |
| Relative pressure error | Reference | 0.110% |
| Maximum absolute boundary flux imbalance | 3.37e−15 | 1.60e−15 |

Both solvers advance 240 steps of size 0.02 on the same 15,872 triangles.
The timing includes reconstruction at all 60 output times, including cell
pressures, and excludes mesh creation, setup, training, validation, rendering
and I/O. Each method ran six times in alternating order after warm-up on
Apple Silicon with single-threaded BLAS. Local training took **7.38 s**.
Assembly and factorization took 0.648 s for full FEM and 0.0144 s for DD-FEM.
The headline ratio applies to repeated online solves with trained components.

Errors use the relative space-time L2 norm over all 60 outputs, including
startup. The velocity norm uses edge-midpoint mass weights and the pressure
norm uses triangle areas. The largest relative outlet flow error was 0.403%.
The JSON lists the inlet first followed by the four outlets in assembly order.
The largest reduced flux residual over individual triangles was 1.01e−15.
Interface midpoint velocities matched exactly after rotating to global axes.

## From local flow data to a global solve

The equations in dimensionless units are

    ∂u/∂t + (u · ∇)u − ν Δu + ∇p = 0,    ∇ · u = 0.

Kinematic viscosity is 0.025. The initial velocity is zero. The rigid walls
have zero velocity at edge midpoints. Openings use the natural traction
ν ∂u/∂n − p n = −p_ext n. The inlet ramp multiplies two harmonics and the
four outlets have different pressure loads. Both methods use Crouzeix–Raviart
linear velocity and constant pressure on each triangle, backward Euler
for the linear terms, and explicit elementwise convection.

1. **Generate local data.** The [two training setups](#local-simulations-used-for-pod)
   use the same `training_runs` generator in [reduced.py](reduced.py).
   The solver and animation read the same saved time levels and component
   boundaries.
2. **Train.** A constrained unsteady Stokes solve lifts port velocities
   into the interior. Subtract the lift and project the fluctuations onto
   the target mesh's zero-trace divergence-free subspace before POD.
   A separate force POD and pivoted QR select nonlinear entries by Q-DEIM.
   The network evaluates 723 of 47,040 local active scalar convection entries.
3. **Assemble.** Match coincident port midpoints and rotate their two
   velocity components to local axes. Keep all 448 port velocity unknowns,
   370 interior modal coefficients and ten mean pressures. One pressure
   multiplier per component imposes zero net flux. Interior modes have zero
   discrete divergence and the port lifts have spatially constant divergence,
   so the net flux constraint enforces cellwise conservation.
4. **Solve and reconstruct.** Reuse a sparse factorization for each time
   step. Recover the zero-mean local pressure response from the current
   port lift, previous velocity and sampled nonlinear force. Add the mean
   pressure multiplier. No full-network pressure solve is needed online.

## A separate recirculation check

![Flow reversal and streamfunction contours at a single fork](results/recirculation.png)

The three-fork case shows strong wall shear. To examine flow reversal,
a separate **full FEM only** run uses one extended fork, viscosity 0.009,
time step 0.004, different pressure loads and 20 cells across the channel.
At time 4.64 the upper branch has positive net flux 0.380, yet the integrated
axial flow from the left wall reaches −0.00185. Closed contours of this
discrete streamfunction indicate a small recirculation zone. Repeating the
run with 28 cells across the channel gave −0.00162 and a net flux of 0.378
at the same time. The reversal persists, though its magnitude is sensitive
to resolution. This case
is excluded from the speedup and DD-FEM accuracy claims.

This is a synthetic, rigid-wall Newtonian model. The errors measure reduction
against a fixed discretization. Clinical validation, mesh convergence of the
network and performance on other flow regimes remain open.

## Reproduce

From this directory with Python 3.11, run the following commands. FFmpeg on
PATH enables MP4 output. The archived H.264 video used macOS AVFoundation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pytest
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q ../../tests/test_vascular_flow_2d.py
python training_video.py
python benchmark.py
python render.py
python recirculation.py
```

Run `python training_video.py` alone to replay the local simulations without
solving the network. It writes `isolated.gif`, `extended.gif`, stills and,
with FFmpeg, `training.mp4` under `runs/training/`. The other scripts write
to `runs/`. Archived outputs are under `results/`.
The tests check divergence and advection of affine fields, an equal-pressure
rest state, Q-DEIM sample evaluation and recovery of monolithic velocity and
pressure with the complete interior basis and all force samples.
