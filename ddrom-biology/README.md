# Biology applications of DD-FEM

These standalone examples explore how a data-driven finite element method
(DD-FEM) can reuse local proper orthogonal decomposition (POD) bases across
larger domains. Each example has its own reproduction instructions.

## Pulsatile flow in compliant vessels

[Example and measurements](vascular-fsi/README.md) · [Local training and assembly](vascular-fsi/README.md#local-training-and-assembly) · [Video](vascular-fsi/results/wave.mp4)

A two-way fluid–structure model couples 2D flow to elastic walls at three
bifurcations. Local stiffening reduced peak mean displacement in the inlet
section by **66.1%**. Hyper-reduced DD-FEM achieved a **22.77× online
speedup** with **0.505% velocity error** and **0.450% displacement error**.

[![Flow and wall motion in the locally stiffened network](vascular-fsi/results/preview.png)](vascular-fsi/results/wave.mp4)

## Inflation of a lung tissue sheet

[Example and measurements](lung-tissue/README.md) · [Local training](lung-tissue/README.md#local-training-and-assembly) · [Stiffening study](lung-tissue/README.md#stiffening-study) · [Video](lung-tissue/results/inflation.mp4)

Thirty 3 × 3 training clusters supply 540 snapshots for a 256-cavity
synthetic sheet. With a fourfold increase in wall stiffness in one region,
hyper-reduced DD-FEM achieved a **20.31× online speedup** with **0.279%
displacement error** and **3.85% wall-stress error** over a full pressure cycle.

[![Cyclic inflation and deflation of a sheet with a stiff region](lung-tissue/results/preview.png)](lung-tissue/results/inflation.mp4)

## Two-dimensional flow through three bifurcations

[Local training animations](vascular-flow-2d/README.md#local-simulations-used-for-pod) · [Training video](vascular-flow-2d/results/training.mp4) · [Network video](vascular-flow-2d/results/wave.mp4) · [Reproduce](vascular-flow-2d/README.md#reproduce) · [Measurements](vascular-flow-2d/results/results.json)

We used 34 local FEM simulations to collect 1,216 velocity snapshots.
The training animations show how we extracted the bend and fork data
from extended vessels. Three local bases serve ten network components. Hyper-reduced DD-FEM achieved a **37.47× online
speedup** with **0.772% velocity error** and **0.110% pressure error**
against 2D incompressible Navier–Stokes FEM on the same mesh.

[![Full and reduced speed, velocity error and vorticity](vascular-flow-2d/results/preview.png)](vascular-flow-2d/results/wave.mp4)

## Pulsatile flow in a branching vascular network

[Example and reproduction steps](vascular-network/README.md) · [Video](vascular-network/results/wave.mp4) · [Measurements](vascular-network/results/results.json)

A single basis trained on isolated vessels predicts pressure and flow in a
synthetic 63-vessel tree. Hyper-reduced DD-FEM evaluates nonlinear drag at
8 of 257 nodes per vessel and conserves flow at all 31 forks. Over three
cycles it achieved an **11.88× online speedup** with **0.0607% pressure
error** relative to the same 1D full FEM discretization.

[![Pressure and velocity during one pulse](vascular-network/results/preview.png)](vascular-network/results/wave.mp4)

## Traveling contraction in a myocardial sheet

[Example and reproduction steps](cardiac-sheet/README.md) · [Video](cardiac-sheet/results/wave.mp4) · [Measurements](cardiac-sheet/results/coarse_steps.json)

A prescribed activation wave travels through a synthetic sheet with rotating
fiber directions. A POD basis trained on 3 × 3 patches transfers to 30 × 30.
Hyper-reduced DD-FEM solves 21 equilibria and interpolates 20 frames with
a cubic spline. Compared with 41 full FEM solves, it achieved a **13.42×
online speedup** with **0.0808% displacement error** and **0.712% fiber strain
error** across all 41 frames. These are numerical comparisons with a dimensionless mechanical model.

[![Traveling activation, deformed sheets, displacement error and boundary reaction](cardiac-sheet/results/preview.png)](cardiac-sheet/results/wave.mp4)

## Plant tissue mechanics

[Run the example and inspect the benchmark](plant-tissue/README.md) ·
[Watch the video](plant-tissue/Plant-Tissue-DD-FEM.mp4)

Can a basis trained on nine cells predict how 900 cells bend? A pressure
gradient bends a clamped sheet of elastic chambers. The reduced model uses
the same local basis and 96 sampled triangles in every cell.

[![A 3 × 3 training patch and the full and reduced 30 × 30 simulations](plant-tissue/comparison.png)](plant-tissue/Plant-Tissue-DD-FEM.mp4)

On the reported Apple Silicon run, hyper-reduced DD-FEM took **0.374 s**
versus **3.998 s** for optimized full FEM across five load steps. This gives
a **10.69× online speedup** and **0.718% final relative displacement error**.
Times are medians of five runs and exclude training and setup.

This synthetic mechanics benchmark measures agreement with full FEM. It has
no experimental calibration or biological validation. Its conforming interface
bases are specific to this example and differ from the shared-decoder method
in the repository's original paper.

## Five-lobed leaf with adaptive sampling

[Run the leaf example](lobed-leaf/README.md) · [Performance report](lobed-leaf/SPEED.md) · [Video](lobed-leaf/adaptive_density.mp4)

The same nine-cell training problems supply local displacement data for a
3,408-cell sheet with five tapered lobes. Each cell uses 100, 112 or 128
sampled triangles, depending on its position and loading.

Across six pressure steps, the adaptive solver took **0.766 s** versus
**6.169 s** for full FEM, an **8.05× online speedup** with **0.302%**
final relative displacement error. The reference is a synthetic elastic
sheet with no experimental calibration.

## DNA-inspired nonlinear elastic rods

The rod examples share a basis of 12 local POD modes trained on two-patch rods.
Each patch evaluates eight of 64 integration points. These synthetic
benchmarks measure continuum mechanics and have no molecular calibration.

### Four-turn helix under bending and twist

[Run the four-turn example](elastic-rod/README.md) · [Video](elastic-rod/rod.mp4) · [Measurements](elastic-rod/benchmark.json)

[![Local modes and the full and hyper-reduced four-turn rods](elastic-rod/rod.png)](elastic-rod/rod.mp4)

The 32-patch rod is 16 times the training length. Across 24 loading steps
the sampled solver achieved **4.93× online speedup** and **0.000371%**
final relative displacement error in the reported combined loading case.

### Self-contact and release in a 16-turn helix

[Run the self-contact example](elastic-rod/contact/README.md) · [Video](elastic-rod/contact/self-contact.mp4) · [Measurements](elastic-rod/contact/cycle.json)

[![Two turns touching and separating, with contact disabled and enforced](elastic-rod/contact/self-contact.png)](elastic-rod/contact/self-contact.mp4)

The 128-patch rod uses the frozen basis and sampling rule from the four-turn
example. Full FEM and DD-FEM detected the same 14 contact steps. The sampled
solver achieved **3.80× online speedup** with **0.000325%** peak reaction
error. The solver handles one active frictionless contact pair at a time.

### Adaptive supercoiling with multiple contacts

[Reproduce the example](elastic-rod/supercoil/multi/README.md#reproduce-the-adaptive-benchmark) · [Performance report](elastic-rod/supercoil/multi/SPEED.md) · [Video](elastic-rod/supercoil/multi/adaptive.mp4)

[![Six-mode outer patches in purple and twelve-mode patches in teal as the twisted rod coils](elastic-rod/supercoil/multi/adaptive.png)](elastic-rod/supercoil/multi/adaptive.mp4)

As the rod twists, the solver switches from six to twelve modes near bends
and contacts. Two regions carry compressive forces before they merge into
a single band. Across 112 equilibria on Apple Silicon, the adaptive solver
took **0.2955 s** versus **2.2934 s** for full FEM, a **7.76× online speedup**.
The peak relative displacement error was **0.04558%**. Compiling the DD-FEM
Newton loop reduced its time to 0.1694 s (13.54× against the same full FEM
implementation).
