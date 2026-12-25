# DNA-inspired nonlinear elastic rod

Can a basis learned from a quarter-turn of a rod predict how four turns bend and twist? In this synthetic test, **12 shared modes** transfer from two patches to 32. The sampled model solves all 24 load increments in **27.6 ms** versus **136.1 ms** for the full model.

[![Full and reduced helical rods under combined end loading, alongside local POD modes and the sampled points](rod.png)](rod.mp4)

[Video](rod.mp4) · [Final frame](rod.png) · [Measurements](benchmark.json)

This benchmark uses dimensionless continuum mechanics. The centerline is a single precurved elastic rod. Its helical shape and material spin are inspired by DNA. The model has no sequence, paired strands, molecular calibration, thermal fluctuations, solvent or self-contact. The frames show static equilibria as the load increases. Playback time has no physical meaning.

[Longer test with self-contact and release](contact/README.md) · [Self-contact video](contact/self-contact.mp4)

[Adaptive supercoiling with multiple contacts](supercoil/multi/README.md) · [Performance report](supercoil/multi/SPEED.md) · [Video](supercoil/multi/adaptive.mp4)

## From local training to the global solve

```mermaid
flowchart LR
    A["32 randomized end loads on two helical patches<br/>Remove endpoint lifts from angle snapshots<br/>Fit 12 interior POD modes"]
    B["Join 32 patches into a four-turn helix<br/>Each common endpoint has one azimuth,<br/>elevation and spin shared by both patches"]
    C["Solve angular equilibrium by Newton iteration<br/>Recover the fine angles and integrate the<br/>centerline under combined bending and twist"]
    A --> B --> C
```

## Results

| Solver | Free unknowns | Points per evaluation | Median online | Speedup | Final displacement error |
|---|---:|---:|---:|---:|---:|
| Full FEM | 6,144 | 2,048 | 136.1 ms | 1.00× | Reference |
| DD-FEM with full integration | 480 | 2,048 | 125.2 ms | 1.09× | 0.000414% |
| DD-FEM with sampled integration | 480 | 256 | 27.6 ms | 4.93× | 0.000371% |

Only the sampled model substantially reduced runtime. Its final tip displacement error was 0.000327% and its combined bending and twist strain error was 0.0641%. The small difference between the two reduced displacement errors can reflect error cancellation.

Displacement error is the Euclidean norm of the difference across all centerline nodes divided by the norm of full-model displacement from rest. The denominator excludes the initial geometry. The strain comparison uses all fine midpoints after subtracting rest strains. Doubling the full mesh to 4,096 elements changed the final displacement at the common nodes by 0.00246% relative to the refined solution. The table measures agreement with the 2,048-element discretization. The small errors do not establish physical accuracy.

The same basis and samples were applied to two additional load paths. Pure axial loading gave 0.00000764% final displacement error. Stronger lateral bending with a different end moment gave **0.282%**. Accuracy depends on the loading direction. The rank and sampling budget were screened on these examples. No long-rod fields entered the POD fit.

## Mechanics and local reduction

The clamped rod has a fixed base position and orientation. Arc length runs from 0 to 4. The frame angles are tangent azimuth φ, elevation θ and material spin ψ. Their rest values are (2πs, 0.34, 4πs). The unit tangent is (cos θ cos φ, cos θ sin φ, sin θ). Integrating the midpoint tangent recovers the centerline and preserves segment lengths.

The two bending components are the rotation of (cos θ φ′, θ′) through −ψ. Twist is ψ′ + sin θ φ′. The strain energy per length is one half the weighted squared difference from the rest strains, with stiffnesses (1, 1.6, 0.72). External work pairs a tip force with position and three generalized end loads with changes in the tip angles. Those angular loads are conjugate to the chosen coordinates. The primary case ramps the force to (1, −0.5, 1.6) and angular loads to (0.08, 0.03, −0.10).

* **Train locally.** Solve 32 randomized two-patch rods. Each has 128 linear angle elements. Remove the linear interpolation of endpoint increments from each of the 64 patch snapshots. Retain the first 12 joint angle POD modes. The animation shows the three components of each of the first three modes.
* **Assemble globally.** Each of 32 patches uses its own 12 coefficients. Adjacent patches share three endpoint angles. The interior modes vanish at both ends. The base frame is fixed, leaving 32 × (12 + 3) free coefficients.
* **Sample locally.** Use eight of 64 midpoints in every patch. Select the closest fine midpoints to Gauss–Legendre nodes and fit positive weights matching discrete polynomial moments through degree seven. The rule is deterministic and independent of the POD training data.
* **Solve.** All variants use a banded Newton solve with an analytic energy Hessian and a maximum free residual below 1e−9 in their own coordinates. The solver assumes a positive definite tangent and avoids the elevation singularity. Coarser load increments caused factorization failures in exploratory runs. The reported cases use 24 increments. Arbitrary loads, buckling and contact are outside this test.

## Reproduce

From this directory, use Python 3.11 or newer and install FFmpeg for MP4 encoding.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python benchmark.py
python check.py
python render.py
```

The benchmark trains from scratch with seed 42, runs one warm-up per solver, then rotates solver order over seven timed runs. Each run starts unloaded and includes all 24 equilibria and fine centerline reconstruction. Training and quadrature construction took 27.2 ms once. Setup, training, checks, disk I/O and rendering are excluded from online timings. Reported runs used Apple Silicon, Python 3.13.5, NumPy 2.3.4 and SciPy 1.16.3.

The scripts overwrite the local JSON measurements, compressed fields and media. The checks cover finite differences of energy derivatives, POD orthogonality, quadrature moments, shared endpoints, projected residual and tangent consistency, displacement error and mesh refinement. The benchmark checks segment lengths, repeatability and solver convergence.
