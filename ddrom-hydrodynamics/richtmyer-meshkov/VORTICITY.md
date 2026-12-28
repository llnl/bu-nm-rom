# Replay the fourth Richtmyer–Meshkov case

This entry point replays one of 14 frozen reduced configurations on the same 4 × 1 problem used for the fourth comparison. The [manifest](benchmark/vorticity.json) fixes the shock Mach number 1.3421997667906242, heavy density 2.5280645336924357, initial interface amplitude 0.08844752708320419 and the two starting locations. Only the eight designated training parents were used to fit the [shear basis](benchmark/runs/rmi_ddonly_vort356/modal/training.json) and [mixing-layer table](benchmark/runs/rmi_pr_preflight/mixing_transfer/fan/shoulders.json).

## Run one configuration

Use Python 3.11 or later with the [example dependencies](requirements.txt) and a local C11 compiler available as `cc`. From this directory, list the methods, then choose one command with a new output directory. Allow 320 MB of disk space per run.

```sh
python -I -B vorticity.py --verify-only
python -I -B vorticity.py harmonic32-r68-autoencoder --output harmonic-replay
python -I -B vorticity.py trace96-packet-r68-pod --output packet-replay
```

Each invocation runs one thread, native FP32 HLLC, SSPRK2 and CFL 0.50. It advances a 768 × 96 period and materializes both periods on the 768 × 192 mesh. Output times run from 0 to 5.2 in increments of 0.05. Add `--diagnostic` and select another output directory to replay the corresponding native stage checks.

Every method name below takes a suffix of `-r68-pod` or `-r68-autoencoder`. Both 4 × 4 tile models retain five means, three analytic coordinates and 68 learned coordinates. The hybrid autoencoder uses a four-unit nonlinear residual decoder.

| Prefix | Reduced representation |
| --- | --- |
| `harmonic32` | One moving wave after startup, with an interior axial velocity correction over 32 columns. |
| `stream32` | The same correction with a separate loop for the aligned section of each output row. |
| `trace96` | Eight axial supports with 96 columns each and a 72-column moving donor shear lift. |
| `trace96-packet` | The same trace-supported state, writing four shear rows at a time. |
| `donormix` | A moving wave with three phase-dependent row templates and conservative tracer redistribution. |
| `donormix-separate` | The same tracer distribution with the emission loop compiled separately. |
| `strip128` | A mixed-rank solver writing uniform segments and nonconstant strips directly to the output grid. |

The two harmonic variants and both trace variants use a rank-24 donor basis obtained from 12 phase-aligned curl harmonics. The harmonic fan has a transversely uniform gas state after two startup steps. The moving shear coordinate comes from the evolved light-material column. The [decoder](benchmark/runs/rmi_pr_preflight/vorticity_transfer/harmonic/adapter.py) takes the inner 32 donor columns and averages successive transverse rows in pairs. Its half-period uses 24 levels, reflected across the other half. It subtracts the mean so the shear increment integrates to zero in each column.

For an axial velocity increment d, the harmonic fan adds ρd to axial momentum and mₓd to energy, using the original axial momentum mₓ. Both increments have zero column sum. The ideal-gas pressure change is −(γ−1)ρd²/2. The driver bounds d using its tabulated envelope and rejects a correction beyond the local acoustic safety bound. The horizontal wave bound includes the additional speed. All exterior traces are unchanged, so internal numerical fluxes cancel in the volume test. The trace-based variants use their own transported coordinate and limiter.

The frozen learned maps initialize these highly compressed wave and shear trials. A shared reduced closure governs the later evolution. A low vorticity norm error does not establish accurate late-time overturning or a sustained benefit from the nonlinear tile decoder. The donor-mixing methods project positive and negative tracer mass changes to equal totals and leave gas quantities unchanged. They address a different error metric.

## Output and integrity

- `trajectory.npz` stores `times` and the complete FP32 `states` array with shape 105 × 192 × 768 × 5. Components are density, axial and transverse momentum, total energy and heavy mass density. The state array occupies 309,657,600 bytes.
- `stage_evidence.npz` stores `time_steps`, `conservation_residual` and `history`. Trace methods also save `shear_samples`.
- `summary.json` records method, model, numerical checks and hashes. The state hash covers the contiguous FP32 array. The file digests cover the serialized outputs.

The launcher checks 63 packaged inputs, both local model checkpoints and the tracer and shear training records. It recreates the frozen native sources in a temporary build directory, restoring trailing whitespace in three inputs and checking all original hashes before compiling. It uses no reference trajectory. The complete training trajectories are required only to repeat the offline fit.

Production timings include native evolution, reconstruction and physical output writes. They exclude compilation, setup, training, archive output and scoring. Single replays cannot reproduce the campaign's statistical timing comparison. AArch64 employs paired stores with the non-temporal hint. The fallback uses ordinary copies. Numerical hashes and timings can differ across compilers and platforms.
