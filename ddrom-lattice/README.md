# DD-FEM for 3D lattice compression

A basis learned from **8 cells** transferred to **1,000 cells** with no
retraining. On the larger specimen, the eccentric compression solve took
0.239 s with DD-FEM and 2.934 s with full FEM. Relative nodal displacement
error was 0.0141% and relative force error was 0.00184%.

For [nonlinear strut-to-strut self-contact](contact/self_contact/README.md),
see the connected solid-plate lattice, its compression and unloading movie,
and the matched FEM timing and accuracy checks.

[![Lattice compression comparison](linear/results/compression.png)](linear/results/compression.mp4)

[Still image](linear/results/compression.png) · [Compression movie](linear/results/compression.mp4) · [Measurements](linear/results/benchmark.json) · [Frozen interface basis](linear/results/basis.npz)

The movie shows a quasistatic ramp obtained by scaling the computed linear
solutions. The deformation scale is 100×. All timing and error values refer
to the final load. The apparent bending in the view is exaggerated.

## From local training to the global solve

```mermaid
flowchart LR
    A["Load a 2 × 2 × 2 lattice in 18 ways<br/>Collect 216 interface displacement snapshots<br/>Retain six rigid and four POD face modes"]
    B["Build a 10 × 10 × 10 specimen<br/>Identify matching faces on neighboring cells<br/>One set of ten coefficients represents<br/>all 27 displacements on each reduced face"]
    C["Condense the cell interiors and solve<br/>shared face and platen displacements<br/>Recover nodal deformation and top reaction"]
    A --> B --> C
```

## Woodpile compression and self-contact

The [8 × 8 woodpile example](contact/woodpile/README.md) follows three small
FEM simulations from training through component assembly and adaptive DD-FEM.
Both solvers first detect contact between layers 3 and 5. The onset estimates
differ by one fine load step. The [sequential validation run](contact/woodpile/results/validation/README.md)
measured **4.15× online speed-up** and **1.24% load-curve error**.
See the [animated walkthrough](contact/woodpile/results/validation/serial/woodpile.mp4)
and [load measurements](contact/woodpile/results/validation/serial/loads.csv).

On 32 cores of a single Dane node, the 8 × 8 adaptive solve took **22.01 min**
versus **179.25 min** for full FEM through 50% compression. See the
[scaling and self-contact plots](contact/woodpile/results/dane/README.md)
and [multicore reproduction guide](contact/woodpile/DANE.md).

The [adaptive 16 × 16 example](contact/woodpile/ADAPTIVE16.md) reuses the
same training specimens. The original run achieved 7.03× speed-up at
1.70% load-curve error. A fresh DD-FEM run achieved 4.34× at 2.95%.
The report includes both paths and a [six-layer animation](contact/woodpile/results/adaptive16/compression.gif).

## Refined meshes

The [mesh refinement study](linear/results/refinement/README.md) covers
two through six elements across a strut and a 1,000-cell specimen with
1,967,497 free displacement degrees of freedom. It compares transferring
the original 10-coordinate basis with training 10 or 13 coordinates on
each new mesh. The refined results and checks are separate from the
two-element baseline above.

## Method and scope

The simple-cubic cell has three intersecting square struts and a 10 mm pitch.
Strut width is one third of the pitch. The material is isotropic with
Young's modulus 1 GPa and Poisson ratio 0.3. Each cell contains 56 solid
trilinear hexahedra with 2 × 2 × 2 Gauss integration and two elements across
a strut. This coarse mesh tests model reduction. Mesh convergence and
physical validation are still open.

1. The [training code](linear/ddfem.py) solves 18 full-order cases on a
   2 × 2 × 2 specimen. The bottom is clamped. Each Cartesian component of
   top displacement is driven separately by six profiles, constant, x, y,
   xy, x² and y², in centered coordinates. Each case contributes the 12
   interior faces once, giving 216 displacement snapshots.
2. After rotation to common face coordinates, six rigid motions are kept
   exactly. Four POD modes capture 99.43% of the remaining snapshot sum
   of squares, exceeding the 99% training threshold. One shared basis
   reduces a face from 27 to 10 unknowns. Each face has its own coefficients,
   shared by the adjacent cells. External side faces use the same basis.
   The top and bottom contact surfaces retain all nodal coordinates.
3. Local static condensation eliminates cell interiors exactly for each
   prescribed face trace. Precomputed cell matrices couple neighboring
   faces. The benchmark reconstructs the complete displacement vector.
   Exact condensation retains all 27 face coordinates as a comparison.
4. The transfer tests use free tangential motion on both loading surfaces,
   three constraints against rigid drift, and zero vertical motion at the
   bottom. Uniform shortening is 0.1% of height. In the eccentric case
   that shortening is multiplied by 0.6 + 0.9 exp(−((x−0.72)²+(y−0.38)²)/0.065),
   where x and y are fractions of the specimen width. This is a prescribed
   indentation profile. No contact search or applied point force is involved.

## Transfer accuracy

Each error is relative to the full solid FEM solution with matching mesh and
boundary conditions. Displacement uses the Euclidean norm over unique nodal
degrees of freedom. The energy norm is √(eᵀKe / uᵀKu). Reaction is the
absolute relative difference in total compressive force at the top.

| Cells | Load | Displacement | Energy norm | Reaction |
|---|---|---:|---:|---:|
| 4³ | Uniform | 0.04720% | 0.6965% | 0.00485% |
| 4³ | Eccentric | 0.04593% | 0.7128% | 0.00433% |
| 6³ | Uniform | 0.02626% | 0.5765% | 0.00332% |
| 6³ | Eccentric | 0.02671% | 0.6306% | 0.00292% |
| 10³ | Uniform | 0.01272% | 0.4585% | 0.00210% |
| 10³ | Eccentric | 0.01412% | 0.5662% | 0.00184% |

At 10³ the eccentric reactions were 1,008.759 N (FEM) and 1,008.778 N
(DD-FEM). Global displacement agreement does not establish local stress
accuracy, especially at reentrant joints.

## Performance

All methods use the same sparse direct backend and reuse the local cell
stiffness. Fresh timings include geometry, global assembly, factorization,
one eccentric solve and full displacement reconstruction. Repeated timings
reuse the numerical factorization for alternating load cases. The controls
also reuse their factorizations.

| Cells | Fresh FEM | Fresh exact condensation | Fresh DD-FEM | Speedup vs FEM | Reused FEM / exact / DD-FEM | Reused speedup vs FEM |
|---|---:|---:|---:|---:|---:|---:|
| 4³ | 46.25 ms | 63.79 ms | 13.51 ms | 3.42× | 1.232 / 0.902 / 0.311 ms | 3.97× |
| 6³ | 199.71 ms | 260.87 ms | 41.79 ms | 4.78× | 6.572 / 4.448 / 1.156 ms | 5.68× |
| 10³ | 2,933.57 ms | 2,920.40 ms | 238.78 ms | 12.29× | 50.471 / 39.832 / 7.802 ms | 6.47× |

The largest free systems contained 330,297, 87,297 and 34,597 unknowns,
respectively. Their isolated process peak resident sizes were 2,441, 3,084
and 610 MiB, including Python and assembly workspace. A smaller condensed
system may require more sparse fill. The 10³ DD-FEM speedups over exact
condensation were 12.23× fresh and 5.11× with factor reuse.

Training, POD and reduced cell assembly took 11.29 ms (median of five),
which the measured savings covered on the first fresh solve for each size.
Common cell preparation, backend compilation, validation, reaction
postprocessing, rendering and file output are excluded. Fresh timings
are medians of three runs and repeated timings are medians of twelve.
Results use Apple Accelerate sparse Cholesky. Timings depend on hardware
and matrix ordering. The non-macOS SciPy fallback has not been benchmarked.

## Reproduction

Run the commands below from `ddrom-lattice/`. Use Python 3.11 or later with NumPy, SciPy and Matplotlib. macOS also needs the Xcode
command-line tools. FFmpeg is needed only for the optional movie and GIF. Allow several GiB of RAM for the largest exact solve.

```sh
python -m pip install -r requirements.txt
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python linear/check.py
python linear/check_transfer.py
python linear/benchmark.py
python linear/render.py --movie
sh preview.sh
```

For a quick check, stop after `check_transfer.py`. The repository includes
the basis, measurements and visualizations. The large displacement archives
are generated locally. For the refined meshes, follow the
[refinement instructions](linear/results/refinement/README.md#reproduce).

The [benchmark](linear/benchmark.py) overwrites the basis, JSON and field
archives in `linear/results/`. Each fields file contains coordinates in meters,
case labels, and full and reduced arrays ordered by load case, node and
displacement component. Omit `--movie` and the preview command for the still image alone. The
original [small example](linear/compression.py) also runs independently.

## Nonlinear hyperelasticity

The [finite-strain example](nonlinear/README.md) uses the same eight-cell
training geometry for incremental neo-Hookean compression. The
[matched benchmark](nonlinear/results/hyper/eqp/jacobian/global/matched/README.md)
compares optimized full FEM and DD-FEM on 64, 216 and 1,000 cells.
On 1,000 cells the speedup was 4.31× for the original load and 4.28×
for the shifted load.

[![Original nonlinear compression example at true scale](nonlinear/results/compression.png)](nonlinear/results/compression.mp4)

## Next experiment

- **Contact** — add platen contact and strut self-contact. A bending-dominated
  lattice with closing gaps would make first contact easier to study.
  Check penetration and reaction balance before assessing speedup.
