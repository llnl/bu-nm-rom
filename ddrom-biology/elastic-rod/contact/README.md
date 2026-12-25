# Self-contact in a 16-turn elastic rod

A clamped helical rod bows sideways and compresses near its midpoint. Two turns touch, slide slightly, and separate when the drive is released. The same displacement basis and integration rule from the four-turn experiment are reused without fitting any new modes.

[![Loading, contact and separation with local cross sections](self-contact.png)](self-contact.mp4)

[MP4](self-contact.mp4) · [Peak frame](self-contact.png) · [Timing and errors](cycle.json) · [Independent distances](separations.json) · [Mesh refinement](refinement.json)

## From local training to the global solve

```mermaid
flowchart LR
    A["Train on two patches under randomized end loads<br/>Freeze the 12 angle modes and eight<br/>elastic sample sites in frozen.npz"]
    B["Copy the model to 128 patches over 16 turns<br/>Share the three endpoint angles<br/>Reconstruct candidate contact segments"]
    C["Solve angular equilibrium with a normal<br/>contact multiplier as the drive rises and falls<br/>Measure minimum separation and reaction"]
    A --> B --> C
```

![Two-patch training geometry, three angle modes and their original four-turn application](../rod.png)

The contact solve reads the same [frozen angle basis and sample sites](frozen.npz).

## What changed

The original two-patch training domain represents one quarter turn. The test has 128 patches spanning 16 turns, four times the previous test length and 64 times the training length. Every patch has its own coefficients for the same 12 POD modes and uses the same eight sampled midpoints out of 64. The frozen archive contains the original basis, indices and weights. The basis SHA-256 is recorded in cycle.json.

The original tip-loading experiment has been replaced by distributed angular springs to drive a reproducible contact and release cycle. The base is fixed and the tip is free. In dimensionless arc length s from 0 to 16, the imposed changes in preferred azimuth, elevation and material spin are

```text
−0.55 sin(2πs) cos(πs/16)
−0.42 exp(−0.5 ((s−8)/0.60)²)
 0.48 sin(2πs/16)
```

At each step the target is scaled by a common load factor. The spring energy density is half the weighted sum of squared deviations from these targets, with weights 65, 85 and 32. The angular springs drive the deformation while the centerline remains free to equilibrate. The full and reduced models share the same inextensible framed rod, intrinsic helical strains and elastic energy. This is a dimensionless mechanics test inspired by DNA geometry. No molecular interactions, thermal dynamics or sequence effects are modeled.

## Contact solution

The tube diameter is 0.09. The solver reconstructs the whole fine centerline every iteration, even for DD-FEM. A hierarchy of bounding balls filters potential contact pairs. The narrow phase minimizes distance between actual straight segments. Pairs whose segment indices differ by less than half a turn are excluded as local neighbors. The closest nonlocal pair must stay at least one diameter apart.

At each iteration the algorithm updates the closest material coordinates and the contact normal. Integrating tangent variations along the interval between the two contact points gives the gap derivative. Two banded solves supply a free correction and normal compliance. A scalar multiplier enforces a compressive reaction with no adhesion or friction. Short-history Anderson mixing stabilizes sliding of the closest pair. Both models check the equilibrium residual in their respective coordinates against 1e−9.

The solver supports one active closest pair at a time. At peak load, the contacting points are about 509 fine elements apart along the rod, roughly one turn. This test was selected to exercise a single contact region. Simultaneous contacts, knotting and continuous collision detection between load increments are outside its scope. Stronger compression can defeat the single-pair iteration.

## Matched benchmark

| Quantity | Full FEM | Sampled DD-FEM |
|---|---:|---:|
| Free angle and mode coefficients | 24,576 | 1,920 |
| Elastic integration points per evaluation | 8,192 | 1,024 |
| Segments checked for contact | 8,192 | 8,192 |
| Median time for 43 equilibria | 1.335 s | 0.352 s |
| Peak normal reaction | 3.141554 | 3.141564 |
| First and last active steps | 19–32 | 19–32 |

The 3.80× speedup uses three alternating runs on Apple Silicon with single-threaded BLAS. Timing includes the nonlinear solves, contact searches, multiplier updates and centerline reconstruction. It excludes setup, validation, the separate control run without contact, rendering and file output. No training is needed for this test.

Peak motion reached 0.885 length units, or 9.83 diameters. Relative centerline displacement error at peak load was **0.0000121%**, computed over all nodes relative to the full displacement from rest. The corresponding strain error was **0.0166%** and the peak normal reaction error was **0.000325%**. The unloaded final state is excluded from relative displacement errors because its denominator vanishes.

## Checks and interpretation

* An independent search uses axis-aligned boxes and endpoint and interior segment minima at all 43 equilibria. It repeats the nonpenetration check with a shorter quarter-turn exclusion. Both models achieved a minimum separation of 0.09 to numerical precision and returned to the unloaded shape.
* Disabling contact in full FEM gives a peak separation of 0.06328, a shortfall of 29.7% of the diameter. The animation compares this control with the constrained DD-FEM solution. Its discs show separation in the local normal section, with identical magnification for both cases at each step. The gap chart shows equilibrium steps in order, not physical time.
* The checker differentiates the fixed-pair distance numerically and reconstructs force balance at peak load. The active steps agree in full FEM, DD-FEM and the refined full solve.
* Doubling the full mesh to 16,384 elements changed peak displacement by 0.000580% and peak reaction by 0.000709%. Agreement with the original discrete reference therefore exceeds the estimated mesh accuracy. These results describe this load path only.

## Reproduce

Use Python 3.11 or newer and FFmpeg for video encoding. Run in this directory.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python cycle.py
python validate.py
python refine.py
python movie.py
```

The scripts regenerate the field archive, JSON files and media. The frozen basis is included. The validator checks the frozen basis hash. If the parent directory contains a regenerated `rod_fields.npz`, the validator also checks that the modes are orthonormal and span the same POD space (absolute tolerance 1e−10). This allows equivalent sign changes and rotations. Sample indices must match exactly, while weights may differ by roundoff (absolute and relative tolerances 1e−12). The animation uses only solved equilibria, with a longer hold at peak load.
