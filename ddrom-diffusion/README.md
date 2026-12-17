# Data-driven finite elements for 1D diffusion

Learn a local basis for the heat equation on a unit interval, assemble copies
of that basis on a long interval, and compare the resulting reduced solve with
continuous piecewise-linear (P1) finite elements. This is a linear POD tutorial
with two analytic endpoint lifts per tile and explicit shared endpoint
coordinates. The accompanying paper develops a nonlinear shared decoder
without interface bases.

## Run the tutorial

From the repository root, use Python 3.11 and the tutorial's local requirements.

```bash
cd ddrom-diffusion
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python verify.py
.venv/bin/python diffusion.py --output runs/rank8
.venv/bin/python visualize.py runs/rank8 --maximum-frames 24
```

Choose a fresh output directory for each run. The scripts generate local
snapshots, the POD basis, and both trajectories. Verification checks compare
fine-grid time stepping with the discrete sine solution, compare the assembled
reduced equations with a dense solve, and check fine-grid recovery at full
local rank.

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

## Read the results

The default run uses diffusivity $0.03$, zero temperatures at the outer ends
of $[0,128]$, and 512 fine elements per tile. Both models take 1,200 steps
of size $0.002$ and save 61 fields. The full model has 65,535 free nodal values,
and the reduced model has 1,151 free coordinates.

- `results.json` records relative errors, timing samples, and provenance.
- `results.npz` stores the full and reduced trajectories, local snapshots,
  and POD modes.
- `overview.png`, `full_vs_reduced.gif`, and `interface_zoom.gif` show the
  local basis, trajectories, and errors. The frame cap applies only to the GIFs.

For the default case, expect a peak relative P1 mass-norm error near
$2.04\times10^{-7}$ over the saved times, measured against the discrete
fine-grid solution. The timing summary reports median stepping time and median
stepping time with saved-field reconstruction. Offline training, initial
projection, operator setup, disk writes, and plotting are outside those
timings. Accuracy depends on the input, discretization, and rank. Runtime
depends on the machine and numerical libraries.
