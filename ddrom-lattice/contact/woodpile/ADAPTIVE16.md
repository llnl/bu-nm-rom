# Adaptive DD-FEM for the 16 × 16 woodpile

The original verified run reached **1.70% relative load-curve error** and **7.03× online speed-up** through 50% compression. A fresh run with the packaged model measured **2.95% and 4.34×** against the same FEM reference. The biggest improvement in the original run came at buckling. Between 32.5% and 33.75% compression, FEM lost 281.68 N and the adaptive model lost 301.92 N. The previous reduced model predicted an increase of 61.07 N.

![Adaptive DD-FEM and FEM through all 20 prescribed loads](results/adaptive16/compression.gif)

![Load curves, pointwise error and timing](results/adaptive16/comparison.png)

[Matched loads](./results/adaptive16/loads.csv) · [Summary](./results/adaptive16/summary.json) · [Independent checks](./results/adaptive16/audit.json) · [Solver settings and training file hashes](./results/adaptive16/protocol.json) · [Previous DD-FEM measurements](results/adaptive16/previous.csv)

## From local training to the global solve

```mermaid
flowchart LR
    A["Compress 2 × 2, 4 × 4 and 6 × 6 specimens<br/>Fit local weld and span bases and contact modes<br/>Restore the packaged model from its manifest"]
    B["Tile the six-layer 16 × 16 woodpile<br/>Neighbors share face-mode coordinates<br/>Switch to pretrained contact modes and<br/>enrich selected components during loading"]
    C["Solve reduced equilibrium with contact<br/>Reconstruct all six layers as they buckle<br/>Sum platen reactions over the load path"]
    A --> B --> C
```

The [8 × 8 walkthrough](README.md#1-compress-three-small-specimens-with-full-fem) shows the training specimens, weld modes and shared faces used for this transfer.

## Reproducibility of the performance targets

A fresh DD-FEM calculation from the packaged model passed the physical checks but missed both performance targets. We compared both reduced paths to the **same archived full FEM path**. A full FEM rerun is available in the instructions below.

| Measured result | [Original adaptive run](results/adaptive16/summary.json) | [Packaged model rerun](results/adaptive16/rerun/summary.json) |
|---|---:|---:|
| Online time | 4.49 h | 7.28 h |
| Speed-up over full FEM | 7.03× | 4.34× |
| Relative load-curve error | 1.70% | 2.95% |
| Reaction at 50% | 4,429.60 N | 4,586.54 N |
| Relative displacement error at 50% | 1.93% | 6.47% |
| Final rolling trial | Accepted | Fell back to the ordinary predictor |

At 50% the rerun could not find a descent direction for the temporary rolling force. The unforced solver still converged, but the sixth bottom row moved laterally by −0.041 mm versus −0.168 mm in the original adaptive calculation and −0.187 mm in FEM. Both reduced solutions passed the nodal reassembly, contact, geometry and enrichment checks. The same checks allow different equilibria after buckling. Differences in solve time were already visible before the last step. The original 2% and 5× targets remain sensitive to the loading path and machine performance.

[Fresh measurements](results/adaptive16/rerun/loads.csv) · [Fresh audit](results/adaptive16/rerun/audit.json) · [Fresh curve](results/adaptive16/rerun/comparison.png) · [Fresh sections](results/adaptive16/rerun/layers.png)

## Accuracy and cost of the original run

| Measure | Full FEM | Previous DD-FEM | Adaptive DD-FEM |
|---|---:|---:|---:|
| Online time | 31.59 h | 4.15 h | 4.49 h |
| Speed-up over full FEM | 1× | 7.62× | **7.03×** |
| Relative load-curve error | — | 6.03% | **1.70%** |
| Reaction at 33.75% | 1,757.20 N | 2,207.59 N | 1,775.20 N |
| Load error at 33.75% | — | +25.63% | +1.02% |
| Reaction at 50% | 4,345.17 N | 4,616.26 N | 4,429.60 N |
| Load error at 50% | — | +6.24% | +1.94% |
| Displacement error at 50% | — | 14.63% | 1.93% |

The curve metric is ‖F_DD − F_FEM‖₂ / ‖F_FEM‖₂ over the same 20 prescribed compression levels including zero. Each reaction is the sum of the upper platen multipliers scaled from the quarter model to the complete specimen. Both methods also solved one intermediate level. Those levels count toward runtime only. Displacement errors use the reflected full lattice with each physical node counted once.

**The main remaining discrepancy is at 22.5% compression**, before enrichment. The load error there was +3.94% and the displacement error was 17.76%. The global load criterion does not ensure accurate local fields at every stage.

## Contact and geometry

The 16 × 16 specimen has six layers oriented X, Y, X, Y, X, Y. Its 1,179,648 trilinear bricks give 294,912 bricks and 1,241,162 free displacement coordinates after quarter symmetry. Both methods use the same nonlinear material, corner stabilization, frictionless platens and surface contact model.

Both solvers first detected contact between layers **3 and 5** at 27.5% on the main grid. Separate fine searches bracketed onset at (27.000%, 27.125%] for FEM and (27.125%, 27.250%] for DD-FEM. The reduced result is one 0.125 percentage point increment later. Enrichment starts after that first detection, so the initial contact prediction is unchanged. At 50% both solvers found contacts on layers 1–3 and 3–5. Minimum active gaps were 1.433 µm for FEM and 1.436 µm for DD-FEM. The number of active quarter-domain contact stencils differed, 5,314 versus 4,468. Agreement on layer pairs does not imply identical contact pressures.

![Sections through all six layers at true displacement scale](results/adaptive16/layers.png)

The y = 0 section intersects every layer. The staggered fourth layer lies outside the x = 0 section.

## How the adaptive solve works

1. Reuse the 2 × 2, 4 × 4 and 6 × 6 coupon bases and empirical quadrature from the original study. Retain 1,760,456 of 2,359,296 volume points. Keep full surface contact detection. Continue from the first 10 states of the reduced path through 27.5% with their original 1,691.86 s timer.
2. Switch from 115,198 to 126,814 coordinates using the pretrained contact modes. At each subsequent level, evaluate the unresolved nodal force at a provisional reduced solution. Run a short diagonally preconditioned iteration on a shifted tangent. Rank weld, straight and shared-face blocks by unresolved force and contact activity. Orthogonalize each local response against the current basis and retain its leading singular vectors. This step includes nodal force and tangent work.
3. Use up to 2,400 new directions per update through 40%, then 3,600, with an extra step at 46.25%. At 50% perform three passes of up to 3,800 directions. The 13 updates added 40,200 directions and ended at 167,014 coordinates.
4. At 33.75%, the computed lateral drift triggered a trial with alternating rotation of the five inner rows. At 50%, the secant prediction identified a lagging row between two neighbors rolling in the same direction. Temporary lateral forces helped select a starting state. The solver removed these forces before the equilibrium solve. The energy comparison at 50% uses the initial predictor as its baseline. It does not establish a global minimum.

The [adaptive solver](adaptive16.py) uses reduced states, geometry and residuals for enrichment. It takes no 16 × 16 full FEM snapshots or reactions as solver inputs. We tuned the load schedule and rolling logic after inspecting this benchmark. A separate specimen would be needed to assess generalization.

## Verification and timing

The [checker](check_adaptive16.py) rebuilt all 13 updates twice from the archived probes. The largest subspace discrepancy was 3.87 × 10⁻¹². It also reassembled nodal forces using the original external loads, checked platen balance and verified the contact pairs, gaps and element bounds. The largest relative residual was 2.19 × 10⁻⁸ in the adaptive trial space and 1.62 × 10⁻⁷ in the full FEM free coordinates. All 21 states per model and 15 fine-search states passed the intersection and positive element checks.

Online time was 16,174.24 s against the archived 113,723.17 s full FEM run. It includes the original DD-FEM prefix, the 22.82 s basis switch, probes, rolling trials, enrichment, additional increments and equilibrium solves. It excludes training, initial setup, file I/O, verification, development trials and the separate onset searches. Including setup gives 7.02×. Including setup and both fine searches gives 6.82×. The FEM timer includes a failed Newton attempt near buckling. Removing the entire 32.5%–33.75% interval on both paths gives **6.07×**.

These are single-run timings on the same host, with the archived reference from the earlier study. Earlier variations followed different postbuckling branches. One four-thread contact run reached 1.68% and 8.91× but failed a local basis replay check at 45%. The reported adaptive continuation used one IPC thread for stable contact accumulation and passed the original verification thresholds. The checks on these saved fields repeat reconstruction and equilibrium tests. The separate packaged-model rerun above starts at zero load.

## Reproduce the result

From the repository root, use Bash, a C compiler and the [woodpile dependencies](README.md#reproduce-the-example). The recorded system used Apple silicon, macOS Accelerate, Python 3.13.5, NumPy 2.3.4, SciPy 1.16.3 and IPC Toolkit 1.6.1. Other Unix systems need CBLAS headers and a linkable BLAS library. The SciPy sparse fallback has different performance. Allow substantial RAM and multiple gigabytes of free disk for the full 16 × 16 solve.

```bash
cd ddrom-lattice/contact/woodpile
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash run16.sh check
bash run16.sh archive pictures
```

The [small check](check16.py) verifies model hashes, local projected forces and tangents, both sets of archived metrics, contact records and six-layer coverage. The second command rebuilds the GIF and both PNGs in `runs/pictures/volume/figures16/` using the archived midplane coordinates and tables. The GIF holds each converged load state without interpolating the buckling event. The orange comparison curve comes from the [earlier two-stage study](results/adaptive16/previous.csv).

### Run a new prediction and full FEM comparison

```bash
bash run16.sh pretrained test16
bash run16.sh reference test16
bash run16.sh verify test16
bash run16.sh figures test16
```

1. The [driver](run16.sh) restores the [packaged training data](pretrained/manifest.json) from the small specimens. It solves the reduced model from zero compression to the first observed contact and launches adaptive enrichment through 50%. The first command makes the prediction without access to any full FEM target solution.
2. The [reference driver](transfer16.py) runs an independent FEM trajectory. Each model also runs a separate fine contact search. The base solve and FEM use four IPC threads and the adaptive continuation uses one. BLAS uses one thread. The reference driver allows 6,400 iterations from the beginning. The archived FEM run originally encountered a 1,600-iteration limit before switching to 6,400. The number of substeps and measured times can differ.
3. Verification rebuilds the local updates and checks the two new equilibrium paths. It records `target_met` in the summary and prints a warning if the run misses the performance targets. To make either miss return a nonzero exit status, run `WOODPILE_CASE=test16 python check_adaptive16.py --require-targets`.
4. The [renderer](show_adaptive16.py) extracts matched y = 0 sections from the new fields and regenerates the plots and GIF. It retains the earlier two-stage curve for context.

All new outputs go to `runs/test16/volume/`. The `compression16/` directory contains the base, FEM and contact-search histories. The `adaptive16_run/` directory holds the adaptive states, enrichment data, audit, measurements, images and animation. The public archive includes compact sections, histories and diagnostics. Full nodal arrays and update files are regenerated by the solver.

### Retrain or resume

Run `bash run16.sh all fresh16` with an unused case name to retrain on 2 × 2, 4 × 4 and 6 × 6 woodpiles, then solve, verify and render. For an existing training directory created with `bash run.sh train fresh16`, start at `bash run16.sh predict fresh16`, followed by the reference, verification and figures commands with the same name. The 8 × 8 test is optional. The [component training walkthrough](README.md) shows how local modes and integration rules are formed. The original training archive contains extra unused basis columns. The compact file therefore has a different hash and retains the same selected columns.

To resume an interrupted solve, select the same case and run **only the command for the incomplete stage**. Use the same input files and continue with the remaining stages. A restart requires a saved history and populated checkpoints.

```bash
export WOODPILE_CASE=test16 WOODPILE_GRID=uniform2
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python transfer16.py base --resume
python adaptive16.py --resume
python transfer16.py base --onset --resume
python transfer16.py fem --resume
python transfer16.py fem --onset --resume
```
