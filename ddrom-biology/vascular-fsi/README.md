# Pulsatile flow in compliant vessels

[Animation](results/wave.mp4) · [Training and pressure traces](results/training.png) · [Measurements](results/results.json) · [Reproduce](#reproduce)

How much does a short stiff section change arterial wall motion? In this
synthetic 2D benchmark, raising the elastic modulus locally to three times
its baseline value reduced peak mean displacement in that section by
**66.1%**. Hyper-reduced DD-FEM reproduced the coupled solution **22.77×
faster online** with a **0.450%** space–time displacement error.

[![Two-way flow and wall response during the last two pulses](results/preview.png)](results/wave.mp4)

The speed maps share a color scale. The third panel shows the reduced
thin-wall hoop stress estimate. The fourth shows the magnitude of the
velocity difference evaluated at corresponding reference triangle centroids
and displayed on the deformed full FEM mesh.
The trace below compares mean outward motion over the same inlet section.
The animation magnifies wall displacements 2.5× and extends them into the
mesh harmonically for display. All quantities are dimensionless.

## Inlet wall motion

[Watch the inlet close-up](results/wall-motion.mp4). The dashed lines mark the
resting walls. Blue and orange show the uniform and stiffened FEM solutions.
Open circles show the stiffened DD-FEM prediction. This view magnifies
displacement by 10×. The trace and numerical readouts use the actual
displacements divided by the reference radius. Over all 240 steps, peak mean
motion in the shaded region reached 6.55% of the radius for the uniform wall
and 2.22% for the stiffened wall.

## Two-way coupling

Five straight vessels, two bends and three T-junctions connect one inlet
to four outlets. The inlet pressure rises smoothly into a two-harmonic pulse
of period 1.6. Four unequal outlet pressures ramp up from zero. The single
tube check uses 43% of the network inlet pressure and the first outlet.

The [fluid solver](../vascular-flow-2d/vessels.py) discretizes incompressible
Navier–Stokes with Crouzeix–Raviart velocities and cellwise constant pressure.
The [coupled solver](fsi.py) adds a continuous, piecewise linear membrane
with normal displacement d and velocity v. Its ends are supported at each
component opening. With wall coordinate s, the structural equation is

    h ∂v/∂t + 0.65 v − ∂/∂s (8 h ∂d/∂s) + (E h / R²) d = fluid traction
    ∂d/∂t = v

The reference radius R is 0.5, thickness h is 0.08 and baseline modulus E
is 280. A midpoint map W enforces fluid velocity equal to wall velocity.
Its transpose transfers the fluid residual into the structural equations,
preserving interface work. The solver advances both fields in one linear
system per step, using backward Euler with explicit convection. Fluid
pressure drives expansion, and wall velocity changes the flow needed to
satisfy incompressibility.

This is a small-displacement model on a fixed reference domain. It excludes
geometry updates, tangential wall motion and finite-strain material effects.
The hoop stress estimate E d / R is a scalar proxy, especially at junctions.
Peak absolute displacement in the locally stiffened network was 0.03245,
about 6.5% of the reference radius. This benchmark measures reduction error
against the same FEM discretization. It has no patient-specific calibration
or clinical validation.

## Local training and assembly

![Three component training snapshots, pressure histories and displacement](results/training.png)

1. **Generate local data.** For each shape, [training.py](training.py) runs
   20 wall-only simulations with varying thickness, stiffness and spatially
   varying pressure waves. Each yields 20 displacement snapshots. Six
   additional coupled runs per shape supply 40 velocity snapshots each.
   Straight extensions develop the flow entering and leaving a bend or
   bifurcation. Only the central component is retained. The fluid library
   also includes the [rigid-wall training runs](../vascular-flow-2d/README.md#local-simulations-used-for-pod).
   The ten-component test network supplies no training fields.
2. **Train bases.** A wall POD represents displacement and velocity.
   Local constrained Stokes solves extend port and moving-wall velocities
   into the fluid. Subtracting those extensions and projecting onto the
   discrete divergence-free interior space gives the velocity POD data.
   Q-DEIM selects scalar entries of the convective force for hyper-reduction.
3. **Assemble the network.** Rotate and identify matching port velocities.
   Keep all port velocities, the local wall and interior velocity coefficients,
   and one mean pressure per component. The pressure equations balance
   port flux against moving-wall storage.
4. **Solve and reconstruct.** Factor the coupled matrix once per material
   case. Evaluate sampled convection each step. At output times reconstruct
   velocity, wall displacement and cell pressure using the local operators.

| Component | Rigid + moving velocity snapshots | Wall modes | Interior velocity modes | Convection samples |
|---|---:|---:|---:|---:|
| Straight | 272 + 240 | 18 | 45 | 82 |
| Bend | 472 + 240 | 18 | 55 | 100 |
| Bifurcation | 472 + 240 | 28 | 76 | 130 |

The upper plots show the fourth moving-wall run at time 1.20. The orange
overlay is a separately scaled first wall POD mode. The pressure probes
average cells near the midpoint of the inlet, upper bend and upper-left
terminal tube. Pressure maxima shift between cycles, so these traces do
not establish a single pulse wave speed.

## From local training to the global solve

```mermaid
flowchart LR
    A["Pressure-load walls and pulse local vessels<br/>Train wall and interior velocity POD modes<br/>for tubes, bends and bifurcations"]
    B["Rotate and join ten components<br/>Matching ports share velocity coordinates<br/>Mean pressure balances port flux<br/>against the moving wall’s storage"]
    C["Solve 1,231 coupled unknowns per step<br/>Recover wall motion, pressure and velocity<br/>Measure hoop stress and inlet expansion"]
    A --> B --> C
```

## Measurements

| Case | FEM (s) | DD-FEM (s) | Speedup | Velocity | Pressure | Displacement | Hoop stress |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single tube | 0.2209 | 0.0121 | 18.31× | 0.088% | 0.044% | 0.139% | 0.139% |
| Uniform network | 2.6484 | 0.1184 | 22.36× | 0.517% | 0.148% | 0.410% | 0.410% |
| Local stiffening | 2.6835 | 0.1178 | 22.77× | 0.505% | 0.136% | 0.450% | 0.403% |
| Heterogeneous network | 2.6867 | 0.1167 | 23.02× | 0.535% | 0.165% | 0.385% | 0.443% |

In the locally stiffened case, only the inlet tube has a varying modulus,
with E/280 = 1 + 2 exp(−((x − 1.42)/0.49)²) in local coordinates. Peak
displacement averaged over both walls within 0.29 of x = 1.42 fell from
0.032737 to 0.011096 in FEM. DD-FEM gave 0.011099. In the heterogeneous
case, ten component multipliers range linearly from 0.85 to 2 in assembly order.

Both solvers use 16 subdivisions across the vessel, viscosity 0.025 and
240 equal steps of 0.02 over three cycles. Timings include field reconstruction
every fourth step. A separate run checks those outputs and computes relative
space–time L2 errors at **all 240 steps** with fluid mass, cell area and
lumped wall-length weights. The reduced network has 1,231 coupled unknowns
compared with 63,545 for full FEM.

Timings are medians of alternating runs after warm-up on macOS arm64 with
one BLAS thread. There were six repetitions for local stiffening and two
for each other case. The online comparison excludes shared local training
(18.91 s), assembly and factorization (0.942 s full, 0.046 s reduced for
local stiffening), validation, file output and rendering. Training is a
one-time cost when reusing these bases across material cases.

In the single tube, compliant and rigid FEM velocity histories differed
by 5.37% relative to rigid FEM. In the locally stiffened network, the largest
absolute residual in inlet flow minus outlet flow minus wall storage rate
was below 8 × 10⁻¹⁵ for both solvers. The [tests](../../tests/test_vascular_fsi.py)
also check transfer of virtual work, common-pressure expansion, stiffening,
untruncated recovery and a held-out pulse with truncated bases.

## Reproduce

Run from this directory with Python 3.11 or newer. Keep the sibling
[2D flow example](../vascular-flow-2d/) alongside this directory.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python benchmark.py
python render.py
python wall_motion.py
python diagnostics.py
```

Outputs go to the ignored `runs/` directory. The renderer writes 41 PNG
frames, a preview and a GIF. It also encodes MP4 when FFmpeg with libx264
is available. The supplied MP4 uses the macOS H.264 encoder. To run the
focused tests, install pytest and run `python -m pytest -q ../../tests/test_vascular_fsi.py`.
