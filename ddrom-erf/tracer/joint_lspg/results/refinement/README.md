# How accurately does the native tracer model transport a plume?

**Use exact translation for physical accuracy.** At the native resolution, the long run has 1.886% space–time error and 2.989% final error even before reducing the model. The native solver is a useful control for agreement with the given discretization and for wall time. Increasing only its number of time steps leaves substantial spatial error.

![Spatial and temporal convergence, error over time and mass checks for three periodic shear tests](convergence.png)

[All runs](levels.csv) · [Frame histories](frames.csv) · [Successive differences](changes.csv) · [Resolution decisions](resolution.json) · [Verification code](../../refinement.py)

## Measured field errors

| Workload | Native grid | Native space–time | Worst native frame | Worst native peak error | Finest space–time |
|---|---:|---:|---:|---:|---:|
| Single plume, 80 steps | 64 × 64 | 0.60650% | 0.94560% | 0.28155% | 0.002706% |
| Eight plumes, 80 steps | 256 × 256 | 0.35065% | 0.54286% | 0.12482% | 0.001551% |
| Eight plumes, 800 steps | 256 × 256 | 1.88644% | 2.98910% | 0.80021% | 0.006586% |

Each relative field error divides the Euclidean norm of the difference by the norm of the exact tracer on the same grid. Space–time errors pool every returned value with equal weight, including the initial field. Peak error compares the largest concentration in each frame with the exact peak at that frame and reports the maximum relative discrepancy. The two short tests use all 81 frames through 1.2079259282 s. The long test uses 201 frames, one every four native steps through 12.0792592823 s. The final sample had the largest relative field error in all three native runs.

## Independent refinement

The wind depends only on height, and the model has no vertical transport. The analytical solution evaluates each cosine bell at its periodic upstream location using the local log-law velocity. The verification solver transforms the **complete** third-order upwind stencil along the periodic direction and applies its Runge–Kutta polynomial at every spatial frequency. Integer powers advance a fixed number of full RK3 updates between outputs. There is no startup correction, nonlinear solver, rejected step, filter or clipping. A regression checks the trajectory against a direct flux difference and the native matrix implementation.

We hold domain size, initial conditions, speed and final time fixed. The original spacing is 0.125 m, and the original step is 0.0150990741 s. Separate sweeps double the cells per side through 16× at the finest step and double the step count through 32× on the native mesh. The largest Courant number stayed below 0.835. All Fourier amplification factors have modulus at most one to roundoff. The time-sweep successive differences decrease by roughly eightfold per halving of the step at the fine end, consistent with third-order time accuracy on that mesh.

For common-coordinate histories we solve independent horizontal rows directly at each requested native height. A phase shift evaluates the periodic Fourier interpolant at the native horizontal centers before subsampling the refined grid. This avoids interpolating between different wind speeds. Separate square-mesh checks recompute the final field at **all** refined cell centers, including the refined heights. Successive field differences use the finer solution as the denominator. CSV and JSON errors are fractions.

## Resolution screen

The assumed accuracy threshold is 0.1% for interpreting a 1% model target. We apply it to field and peak errors, successive field and peak differences, and initial mass quadrature error. The relative tolerance for mass drift is 10⁻¹⁰. The crossed block uses both 8× and 16× meshes at both 16× and 32× step counts. The entries below take the largest value in that block for each observable.

| Case | Worst frame | Worst peak | Spatial change, space–time | Temporal change, space–time | Full square final |
|---|---:|---:|---:|---:|---:|
| Single | 0.01544% | 0.000522% | 0.00784% | 0.000129% | 0.01492% |
| Eight | 0.00848% | 0.000206% | 0.00445% | 0.000192% | 0.00857% |
| Long | 0.03676% | 0.002086% | 0.01906% | 0.000810% | 0.03676% |

The finest block passes every screen. The native runs pass the mass checks and exceed the field and peak thresholds. Relative mass drift stayed below 4 × 10⁻¹⁶ in this Fourier verification. Mass is the sum multiplied by cell area before subsampling. A separate initial quadrature check integrates the radial cosine bell analytically. This distinguishes constant discrete mass from accurate sampling of the physical mass. These checks do not test long-run positivity or any threshold event.

## Replay

Run from the example directory with NumPy, Matplotlib and pytest. Choose an empty output folder for a new study.

```bash
python -B -m pytest -q ../../../tests/test_erf_joint_evidence.py
python -B refinement.py --directory /tmp/tracer-refinement
python -B refinement.py --plot-only
```
