# Pulsatile flow in a branching vascular network

Can one basis trained on isolated vessels predict a pulse traveling through
63 connected vessels? This synthetic example has 31 bifurcations and 32
resistive outlets. The inlet pressure drives three cycles from rest.

[Video](results/wave.mp4) · [Still frame](results/preview.png) · [Measurements](results/results.json) · [Local basis and quadrature](results/basis.npz)

[![Reduced pressure and velocity maps with full FEM and reduced traces](results/preview.png)](results/wave.mp4)

The animation shows the last cycle. Follow the pressure pulse from the root
toward the tips. The right panels show the last pressure cell of the uppermost
outlet and the inlet flow rate. The dark curves show full FEM, orange dots
show hyper-reduced DD-FEM, and the teal marker tracks the current time.
Both maps use fixed color scales and average four cells per displayed segment.

## From local training to the global solve

```mermaid
flowchart LR
    A["12 single vessels with two pressure drives<br/>Collect 960 flow snapshots and remove end lifts<br/>Fit three zero-endpoint modes and drag weights"]
    B["Assemble 63 vessels at 31 forks<br/>A single junction pressure enforces<br/>parent flow = sum of daughter flows"]
    C["Advance vessel flow and junction pressures<br/>Recover cell pressure and mean velocity<br/>Track the pulse from root to outlets"]
    A --> B --> C
```

![Flow snapshots and three trained zero-endpoint modes of an isolated vessel](results/local-flow.png)

The left panel uses saved flows 10, 20, 30 and 40 from the first seeded [single-vessel solve](vascular_flow.py). The right panel shows the three interior columns of the [published basis](results/basis.npz).

## Matched benchmark

| Method | Linear system size | Drag samples per vessel | Median online | Speedup | Pressure error | Flow error | Velocity error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full FEM | 16,222 | 257 | 121.12 ms | 1.00× | Reference | Reference | Reference |
| Hyper-reduced DD-FEM, 10 modes | 787 | 36 | 18.49 ms | 6.55× | 0.000392% | 0.000059% | 0.000058% |
| DD-FEM, 3 modes | 346 | 257 | 21.85 ms | 5.54× | 0.06064% | 0.01290% | 0.00806% |
| **Hyper-reduced DD-FEM, 3 modes** | **346** | **8** | **10.20 ms** | **11.88×** | **0.06071%** | **0.01301%** | **0.00821%** |

All methods use 256 cells per vessel, 480 steps of size 1/160 and the
same initial and boundary data. Sizes include the 31 junction multipliers
after eliminating pressure locally. Times are medians of 12 runs with
rotating order after a warm-up on Apple Silicon with single-threaded BLAS.
They include reconstruction at 120 output times. Training the three-mode model (63 ms),
setup and factorization, validation, file output and rendering are separate.
The speedup applies to repeated online solves with a trained basis.

Errors are relative space-time L2 norms over all 120 outputs, using cell
lengths for pressure and lumped nodal lengths for flow and velocity. The
JSON stores fractions. Across those outputs, the largest hyper-reduced
flow imbalance at a junction was below 1e-14 in dimensionless units.

## Why keep all 480 steps?

The [parameter study](results/study.json) compares 24 combinations of mode
count, drag sampling budget and time step at the same 120 output times.
Three modes and eight drag samples keep all field errors below 0.1% on the
original pulse. With this basis, doubling the time step pushed pressure error
to 1.69%, velocity error to 1.61% and outlet flow error to 2.22%. All
reported speedups therefore keep the original time grid.

The optimized solver applies small dense local operators and reconstructs
all saved fields in batches. Both solvers preallocate their output. Full FEM
uses the diagonal mass and adjacent cell differences directly. The ten-mode
row reruns the earlier configuration with these same optimizations.

An additional check measures the three-mode model at **all 480 steps**.
On the original pulse, pressure, flow and velocity errors were 0.0609%,
0.0135% and 0.00833%. A second, faster pulse with amplitude modulation
gave 0.1016%, 0.0214% and 0.0139%, respectively. The largest junction flow
imbalance stayed below 1e-14 for both drives. The second test uses the same
network and provides a check on a different forcing history.

## Equations and assembly

On each vessel of constant reference area A, use dimensionless pressure p,
volume flow q, mean velocity q/A and arc length coordinate s. The model is

    0.22 A ∂p/∂t + ∂q/∂s = 0
    (1/A) ∂q/∂t + ∂p/∂s + (0.8/A^1.35) q + (0.7/A²) q |q| = 0.

The prescribed pulse is defined in `vascular_flow.py`. A terminal resistance gives
p = R q at each outlet. The model has linear storage and a synthetic
quadratic drag term. Curvature changes the arc length. Each fork is an
ideal connection with one shared pressure and conserved flow. This 1D
model omits cross-sectional dynamics, bend losses, junction vortices and
patient calibration. Errors measure agreement with this discrete FEM
reference. They do not establish physiological accuracy or mesh convergence.

1. **Train on single vessels.** Solve 12 seeded problems with varying
   areas, lengths and pressure histories at both ends. Collect 960 local
   flow snapshots. No network trajectories enter training.
2. **Build compatible spaces.** Use piecewise linear continuous flow and
   piecewise constant cell pressure. Remove the two endpoint lifts before
   POD. Keep three zero-endpoint modes and both lifts. The pressure basis
   spans the discrete derivatives of the flow functions. This preserves
   the cellwise storage equation after reconstruction.
3. **Assemble the network.** Scale the same local operators by each
   vessel's area and length. A Lagrange multiplier at each fork imposes
   parent outflow equal to the sum of daughter inflows and supplies the
   shared junction pressure in the momentum equation.
4. **Advance in time.** Use backward Euler for the linear terms and lag
   the quadratic drag by one step. Eliminate cell pressures, factor the
   constant sparse matrix once, solve for flow and junction pressures,
   and recover the cell pressures. Hyper-reduction evaluates only the
   selected nonlinear drag samples. Greedy selection and nonnegative least
   squares fit projected drag moments from local training data.

## Reproduce

Run from this directory with Python 3.11. FFmpeg on PATH enables MP4 output.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install pytest
python -m pytest -q ../../tests/test_vascular_network.py
python benchmark.py
python study.py
python render.py
```

The [pytest suite](../../tests/test_vascular_network.py) checks endpoint traces,
quadrature, input validation, output stride and solver restart. Regression
tests cover signed steady pressure drops, full-rank recovery, cell storage,
junction balance, reference probes on the 63-vessel network, archived model
errors and retraining with a different inlet waveform. Use `-m regression`
to select just those cases. Timings depend on the machine and are excluded
from the assertions.

The benchmark refits the basis and writes to runs/. The archived files in
results/ are separate. The included H.264 video was encoded from the same
41 PNG frames with macOS AVFoundation.
