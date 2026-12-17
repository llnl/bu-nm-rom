# Train on small woodpiles and compress an 8 × 8 lattice

Can a weld that learns how to bend on a small specimen predict when filaments
will touch in a larger one? In this test, **full FEM and adaptive DD-FEM first
detect contact between layers 3 and 5**, one fine compression step apart.
Across three new comparisons, DD-FEM ran **about 4× faster online**
with **about 1.25% load-curve error**. The sequential rerun shown below
measured **4.15× speed-up** and **1.24% load-curve error**.

**Multicore results on Dane.** On 32 cores, the same 8 × 8 comparison through
50% compression measured **8.14× online speed-up** and **1.27% load-curve error**.
The [Dane report](results/dane/README.md) includes a separate 1–32 core sweep
through 5% compression. [Reproduce both stages or redraw the plots](DANE.md).

[Validation report](results/validation/README.md) · [Watch the 35-second MP4](results/validation/serial/woodpile.mp4) · [Compare all runs](results/validation/comparison.csv) · [Reproduce the example](#reproduce-the-example)

[![Sequential rerun showing three training specimens, component transfer and the 8 × 8 comparison with full FEM](results/validation/serial/results.png)](results/validation/serial/woodpile.mp4)

The [16 × 16 follow-up](ADAPTIVE16.md) reuses these local models on four times as many bricks. The original adaptive run measured 7.03× speed-up and 1.70% load-curve error. A fresh run measured 4.34× and 2.95%. [Watch the six-layer comparison](results/adaptive16/compression.gif).

The detailed training figures below illustrate the original benchmark.
The [rerun](results/validation/README.md) used the same retained ranks and
needed two fewer intermediate steps on the 6 × 6 specimen.

## 1. Compress three small specimens with full FEM

![The 2 × 2, 4 × 4 and 6 × 6 training runs at 32.5% compression, with a cut through the six layers](results/training.png)

The two counts measure in-plane pitches. All specimens have six alternating
layers, **X, Y, X, Y, X, Y** from bottom to top. The fourth layer is shifted
laterally by half a pitch. Crossings share nodes over a flattened weld.
There is one connected solid. The end faces of the filaments are free.

| Geometry and loading | Value |
| --- | --- |
| Pitch, nominal filament diameter, layer height | 0.540, 0.230, 0.190 mm |
| 8 × 8 specimen before compression | 4.32 × 4.32 × 1.14 mm |
| Compressible neo-Hookean material | Young's modulus 1 GPa, Poisson ratio 0.30 |
| Loading | Quasistatic compression between flat, rigid, frictionless platens |
| Final travel | 0.570 mm, or 50% engineering compression |

[The training driver](run.sh) solves each coupon with trilinear hexahedra
and saves the three displacement components at each node. The initial POD
uses the 2 × 2 and 4 × 4 trajectories through 50% and the 6 × 6 trajectory
through 45%. Two later 6 × 6 snapshots at 47.5% and 50% supply extra modes
for densification. Selected 6 × 6 displacement increments also help predict
sudden row motion. The 8 × 8 full FEM solution is reserved for comparison.

## 2. Learn separate 3D bases and integration rules

![Two local component meshes, magnitudes of the first two vector POD modes and four- or eight-point quadrature regions](results/components.png)

[Component extraction](weld_pod.py) separates fused crossings, straight
filament spans and their shared faces. [Vector POD](volume_pod.py) rotates
or reflects matching pieces into a common frame, separates affine motion and
takes an SVD of the local displacement snapshots. Each mode couples all
three spatial directions. The color in the mode panels shows vector magnitude.

| Two representative templates | Local displacement DOFs | Snapshot columns | Initial POD modes | Material points retained |
| --- | ---: | ---: | ---: | ---: |
| Weld | 3,495 | 380 | 184 | 5,132 / 6,144 |
| Straight span | 2,295 | 608 | 130 | 2,764 / 4,096 |

Snapshot columns include symmetry-related copies. Mode counts precede
interface assembly, symmetry constraints and any explicit platen coordinates.
Ranks vary by layer and geometry. See [the rank settings](schedule.json).

[Empirical quadrature](volume_rule.py) uses projected nonlinear force histories
to select bricks where four Gauss points can replace eight. The weights
preserve volume, and a stiffness correction restores the linear response at
the reference configuration. This keeps 440,104 of 589,824 material points
in the test quarter. The surface contact calculation retains all candidates.

## 3. Transfer the components to the 8 × 8 mesh

![A weld template at four locations in the 6 × 6 quarter and nine locations in the 8 × 8 quarter, drawn at the same scale](results/assembly.png)

The highlighted weld uses the same basis at every matching location. Each
copy has independent coefficients. Shared face coordinates enforce compatible
motion between neighbors. The test quarter has **70 welds, 156 straight
spans and 312 shared faces** across 32 templates.

Both solvers use the same two reflection planes and the same mesh. The
complete specimen has 294,912 bricks. The solved quarter has 73,728 bricks
and 315,562 free nodal coordinates. The images reflect that quarter to show
the specimen. This symmetry restricts the possible buckling paths.

## 4. Solve through buckling, contact and densification

![8 × 8 DD-FEM at 32.5% compression with the load curves and full FEM and DD-FEM center sections](results/transfer.png)

1. [Start with 31,126 coordinates](prefix.py). Assemble the material residual
   and tangent in [local modal blocks](volume_direct.c). The [linear
   solver](volume_block.py) orders interior blocks for elimination before
   shared faces and checks corrections against the current contact tangent.
2. Watch the reduced solution's own reaction. When two successive states have
   parallel-filament contact and the load falls by more than 3%, activate the
   [late 6 × 6 modes](contact_coupon.py). The recorded switch was at 32.5%
   compression, bringing the trial space to 34,358 coordinates.
3. [Adapt locally](contact_pod.py) at the eight remaining load levels. A short
   diagonally preconditioned iteration on the current full-coordinate tangent
   collects responses to the reduced iterate's nodal imbalance. It uses up to
   64 steps. A local SVD selects up to four new directions per block and 570
   total per update. The last solve has **38,918 coordinates**. These probes
   and updates count toward online time. They use no reference displacements.

The contact criterion is the first active barrier stencil between previously
separated, parallel filaments. The barrier activates within 1.5 µm, so onset
is an interval for near-contact. Welds and platen reactions are excluded.
Both solvers also use a [corner Jacobian barrier](corner_guard.py) above
35% compression to limit element distortion.

## 5. Follow all six layers

![Unloaded and compressed woodpile sections with all six layers labeled by original height and direction](results/layers.png)

Every cross-section uses the **y = 0 mm** plane. This cuts along the
X filaments and across the Y filaments. The colors track the original
layers through buckling. Layer 4 appears in red. The perpendicular
x = 0 plane passes through gaps between its staggered filaments.

## 6. Compare against full FEM

![Sequential run with online times, final sections and first-contact intervals](results/validation/serial/results.png)

| Measurement | [Original benchmark](results/loads.csv) | [Sequential rerun](results/validation/serial/loads.csv) |
| --- | ---: | ---: |
| Full FEM online time | 5,683.54 s | 4,796.57 s |
| DD-FEM online time | 1,149.84 s | 1,156.73 s |
| Online speed-up | 4.94× | 4.15× |
| Relative load-curve error | 1.24% | 1.24% |
| Relative displacement error at 50% | 2.01% | 1.98% |
| Full FEM reaction at 50% | 1,056.36 N | 1,056.36 N |
| DD-FEM reaction at 50% | 1,074.72 N | 1,074.99 N |

Both runs first detected contact between layers 3 and 5. Full FEM placed
onset in (26.625%, 26.750%] compression and DD-FEM in (26.750%, 26.875%].
Neither solver showed surface intersections at the saved equilibria.

The onset searches advance by 0.125 percentage points. At 50% both methods
also detect contact between layers 1 and 3. The onset search checks
the full contact surface of the modeled quarter. A single section shows
only part of that surface.

The load-curve error divides the Euclidean norm of the difference between
the two reaction vectors by the norm of the full FEM vector at 20 common
compression levels, including zero. The displacement error counts each
physical node once after reflection.

Online speed-up divides full FEM time by DD-FEM time. Both runs include
adaptive basis updates and exclude offline training, model setup, checkpoint
I/O, verification and the separate contact-onset searches. Full FEM took
15.6% less time in the rerun while DD-FEM took 0.6% more. The
[validation report](results/validation/README.md) compares those timings,
the two additional runs and the contact checks.

[Original movie](results/woodpile.mp4) · [Original audit](results/audit.json) · [Sequential audit](results/validation/serial/audit.json) · [All 80 matched observations](results/validation/measurements.csv)

## Reproduce the example

From the repository root on a machine with Bash, Python and a C compiler,
run the following. The solver also uses the sibling [solid kernels](../self_contact).
Keep the repository layout intact.

```bash
cd ddrom-lattice/contact/woodpile
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check.py
```

The small check verifies the packaged input hashes, alternating layers,
quadrature counts and reported metrics. It compares direct reduced force
and tangent assembly with explicit Galerkin projection on a 2 × 2 specimen.

The recorded run used macOS on Apple silicon with Accelerate, Python 3.13.5,
NumPy 2.3.4, SciPy 1.16.3 and IPC Toolkit 1.6.1. The driver limits BLAS to one
thread and uses four IPC threads. Install the Xcode Command Line Tools on
macOS. Other Unix platforms need CBLAS headers and a BLAS library linkable
with `-lblas`. The SciPy fallback uses a different sparse solver and has
not been benchmarked here. Allow several hours for the full workflow.
Use FFmpeg with libx264 on your PATH to encode the movie and GIF.

### Run on multiple cores

Set `WOODPILE_THREADS` before starting Python to control assembly and collision
detection. For the Linux oneMKL sparse solver and the single-node Slurm
launcher, follow the [Dane instructions](DANE.md) from the repository root.

### Regenerate the original visuals without a solve

```bash
python walkthrough.py --stills-only
python walkthrough.py
```

These commands redraw the six figures or regenerate all figures, MP4 and
GIF in `results/`. They read [display geometry](results/views.npz) and
[measurements](results/summary.json). The movie steps through 14 saved
training levels and 20 test levels at true deformation scale. Frame holds
control playback speed. Visible displacements are stored at 0.025 µm
resolution for rendering only. All reported metrics use solver precision.

### Use the included model

```bash
bash run.sh pretrained quick
bash run.sh reference quick
bash run.sh verify quick
bash run.sh figures quick
```

The first command alone runs 8 × 8 DD-FEM. It checks the [input manifest](pretrained/manifest.json),
loads the retained basis columns and quadrature rules, and rebuilds the late
modes from the two small-specimen fields. The original run's [protocol](results/protocol.json)
identifies its larger, untrimmed training archive. The manifest identifies
the compact files used here. Neither training nor the full FEM reference is
needed to make the prediction.

The remaining commands run the independent reference, verify both paths
and save a new walkthrough in `runs/quick/figures/`. The pretrained route
reuses the archived small-specimen display frames for the training panels.
The 8 × 8 panels and metrics come from the new solves.

### Retrain and run the complete comparison

```bash
bash run.sh all fresh
```

This runs `train`, `predict`, `reference`, `verify` and `figures` in order.
Each stage can also be invoked separately with the same case name, for
example `bash run.sh train fresh` followed by `bash run.sh predict fresh`.
Start each experiment with a new name to keep existing checkpoints intact.

| Output under `runs/fresh/` | Contents |
| --- | --- |
| `train/`, `volume/guarded4/`, `volume/contact6/` | Small-specimen displacement histories |
| `volume/all.npz`, `volume/eqp_all.npz`, `volume/contact_modes.npz` | Trained 3D templates, rules and late modes |
| `volume/guided/ddfem8/`, `condensed/guarded/fem8/` | Independent test histories, fields and onset searches |
| `volume/guided/contact.json` | Recomputed checks, times and errors |
| `figures/` | Figures, GIF, MP4, CSV tables and display archive |

[Verification](check_contact_pod.py) reassembles the reduced equilibrium,
reconstructs the online basis additions and checks contact geometry and
reactions. A small projected residual measures equilibrium in the current
trial space. The separate nodal imbalance in [the checks](results/checks.csv)
measures the remaining full-coordinate residual.

To check full FEM equilibrium at every load level on the new fields, run
`python validate_fields.py fresh` after verification. The
[validation instructions](results/validation/README.md#reproduce-the-clean-run)
describe the additional output and the sequential rerun.
