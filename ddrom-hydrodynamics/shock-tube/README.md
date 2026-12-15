# Sod shock tube with local DD-FEM

A diaphragm at the midpoint of a unit tube initially separates two ideal-gas states. Removing it creates a left-going rarefaction, a contact discontinuity, and a right-going shock. The pressure and velocity are continuous across the contact while the density jumps. The animation tracks all three fields and follows the contact in a moving close-up. See the [Clawpack Riemann book](https://www.clawpack.org/riemann_book/html/Euler.html) for the exact wave construction.

![Evolution of density, velocity and pressure, with an enlarged view of the contact](results/sod.gif)

| Initial state | Density | Velocity | Pressure |
|---|---:|---:|---:|
| Left of x = 0.5 | 1 | 0 | 1 |
| Right of x = 0.5 | 0.125 | 0 | 0.1 |

All quantities are dimensionless. The ratio of specific heats is 1.4. The calculation stops at time 0.2, before the waves reach the ends. The reference solver advances the three conservative variables (density, momentum and total energy) using piecewise-constant discontinuous Galerkin elements, a local Lax–Friedrichs (Rusanov) flux, transmissive boundaries and second-order SSP Runge–Kutta stepping. For DG of degree zero the update is equivalent to a first-order finite-volume spatial discretization.

## From a short training tube to the global solve

![Animation of the retained local training sections, POD reconstruction, larger Sod tube and shared interface flux](results/local-to-global.gif)

In the upper panels, the darker of the two green sections supplies the density profile on the right. The dashed curve is its projection onto the trained basis. When the local run finishes, the lower plots advance the separate global Sod problem. The green ruler spans four of its 32 sections, the length of one training tube at the same cell spacing. The right panel enlarges the boundary between sections 23 and 24. The signed readouts give the contribution of that one face to each section’s mass balance.

[View the frame at shock crossing](results/local-to-global.png) · [Inspect all 16 training runs on a common density scale](results/training-cases.png) · [See the local modes and sampled faces](results/local-training.png)

1. **Generate local data.** Run 16 independent 512-cell tubes, each four sections long. Vary density, velocity, pressure and diaphragm position. Reverse the high-pressure side in half of the runs. Save the two central sections every four steps, including the initial condition. This yields 4,128 snapshots of 128 cells each. All global Sod fields are reserved for evaluation.
2. **Train one local element.** Remove each section mean and pool the three conserved fields with equal aggregate energy. Retain a constant mode and nine spatial POD modes. Each field has its own ten coefficients. Separately fit 12 POD modes to the interior face fluxes after subtracting a linear interpolation between the two end fluxes.
3. **Assemble the sections.** Place 32 copies of the local element along the unit tube. At each shared face, compute one Rusanov flux from the adjacent reconstructed traces. It enters the two section balances with opposite signs. The constant mode lets the reduced weak equations enforce a balance for each conserved variable in every section.
4. **Advance the reduced system.** At each Runge–Kutta stage, evaluate 17 of 127 interior faces per section. Pivoted QR chooses 12 faces and five more improve the least-squares reconstruction. Apply the precomputed flux-to-mode map, update the 960 coefficients, and reconstruct the fields at 41 common output times. The full calculation advances 12,288 cell values. Both solvers start from the same piecewise-constant state, with the diaphragm on a section boundary.

### Which initial states were used for local training?

Each training run draws the two gas states independently within the ranges below. The diaphragm starts on a randomly selected cell face in the middle half of the 512-cell tube. Odd-numbered runs put the higher-pressure state on the left and even-numbered runs put it on the right. Run 01, shown in the animation, starts with the diaphragm after cell 174.

| Training state | Density range | Velocity range | Pressure range |
|---|---:|---:|---:|
| Higher-pressure gas | 0.78–1.25 | −0.16–0.18 | 0.70–1.35 |
| Lower-pressure gas | 0.11–0.32 | −0.14–0.17 | 0.09–0.30 |

## Accuracy and timing

Final errors below are relative spatial L1 errors against the analytic solution sampled at the 4,096 cell centers. The two reduced rows use the same trained bases and face samples.

| Method | Steps | Online median | Speedup | Density error | Velocity error | Pressure error |
|---|---:|---:|---:|---:|---:|---:|
| Full DG | 2,160 | 0.360 s | 1.00× | 0.470% | 0.593% | 0.285% |
| Hyper-reduced DD-FEM | 2,160 | 0.272 s | 1.32× | 0.599% | 1.099% | 0.442% |
| Hyper-reduced DD-FEM, 3× time step | 720 | 0.094 s | 3.81× | 0.603% | 1.117% | 0.447% |

Relative to **full DG** at the final time, the 720-step errors are 0.150% in density, 0.538% in velocity and 0.167% in pressure. The shock is the sharper of the two right-going features. The table locates each front by a linearly interpolated midpoint of its density jump.

| Front at t = 0.2 | Exact | Full DG | DD-FEM, 720 steps |
|---|---:|---:|---:|
| Contact | 0.685491 | 0.684529 | 0.684096 |
| Shock | 0.850431 | 0.850659 | 0.850571 |

The reduced shock-position error is 0.57 fine cells. The contact is spread over several cells by numerical diffusion and its midpoint is 5.71 cells left of the exact position. The analytic rarefaction occupies x = 0.26336 to 0.48595. Within that interval the reduced density error is 0.769%. The reduced solution also shows oscillations near discontinuities. Over the 41 outputs its minimum pressure is 0.0716, compared with the initial minimum of 0.1. The time-step comparison applies to this tube and these trained modes.

For each conserved quantity we subtract the time-integrated net boundary flux from the change in its domain integral. All three maximum absolute residuals were below 5 × 10⁻¹⁵ at saved times for the 720-step run. The pressure difference at the ends provides a net momentum input.

Timings are the median of five runs after warm-up on macOS arm64 with single-threaded BLAS. They include the time integration, reconstruction and checks at the same 41 output times. Offline training and preparation of the reduced operators took 0.379 s. File I/O and drawing are outside the timed runs. The [benchmark JSON](results/benchmark.json) includes every timing, field error, positivity diagnostic and face index.

## Nonlinear manifold at the shock

A local autoencoder with a conservative averaging encoder and a learned front profile reduces ringing while keeping the same 30 coordinates per section. At 720 steps its final shock was 9.0 fine cells wide, compared with 14.8 for hyper-reduced POD and 7.7 for full DG. [See the moving-front comparison and fixed-decoder controls](AUTOENCODER.md).

The [one-hidden-layer masked decoder](AUTOENCODER.md#shallow-masked-decoder) uses a sparse output layer to evaluate just the hidden units needed at flux faces.

## Reproduce

From this directory, with Python 3.11 or later, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python benchmark.py
python visualize.py
python training_workflow.py
```

The benchmark writes the trajectories to `runs/fields.npz` and the measurements to `results/benchmark.json`. The renderers write the animations and figures to `results/`. The local-to-global renderer replays the local training runs with the benchmark seed and reads the stored basis and global fields. The [solver](shock_tube.py) contains the exact solution, full solver, training procedure and reduced assembly. To run the [focused tests](../../tests/test_shock_tube.py), install pytest and run `python -m pytest -q ../../tests/test_shock_tube.py` from this directory.
