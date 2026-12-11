# Fully connected solid lattice under compression

[Watch the 1,000-strut cycle](DD-FEM-1000-solid-plates.mp4) ·
[Peak frame](DD-FEM-1000-solid-plates.png) · [Mesh](mesh1000.npz)

The lattice has nine 1 mm thick neo-Hookean plates between ten tiers of
bowed struts. All interfaces share nodes and element faces. Both the
plate and strut elements carry three displacement components per node.
There are no internal guide springs, crown springs or rigid junctions.
At 6% shortening, the optimized DD-FEM result shown in the movie agrees
with FEM on all 1,500 active node pairs. Its top reaction differs by 0.01401%.

**Stability limit.** A full-order tangent check first found a negative
curvature direction at the sampled 4% strain in both sizes. The mode
is predominantly lateral. The movie continues along the symmetric
equilibrium branch to 6% and back. An imperfect specimen may buckle
onto another branch. The timing and accuracy comparisons concern
equilibrium on this branch. A separate post-buckling simulation would
be needed to predict the shape after instability.

## Optimized solver

The [follow-up benchmark](optimized/README.md) applies empirical quadrature
to both the plates and struts, assembles directly in reduced coordinates
and eliminates interior unknowns locally. It reached 0.240 s for the
same symmetry-reduced ten-tier cycle with 0.00732% global displacement
error at peak compression. The movie uses these optimized fields. Its final
[results card](optimized/summary1000.png) reports the measured speedup and
peak errors. The tables below document the earlier solver.

## Geometry and constraints

| Quantity | 64 struts | 1,000 struts |
|---|---:|---:|
| Pair columns × rows × tiers | 2 × 4 × 4 | 5 × 10 × 10 |
| Nodes | 21,861 | 358,677 |
| Strut bricks | 6,144 | 96,000 |
| Plate bricks | 5,184 | 97,200 |
| Physical free displacement coordinates | 63,603 | 1,062,423 |
| Candidate node pairs | 2,208 | 34,500 |
| Active pairs at 6% | 96 | 1,500 |

The reference material uses E = 1,000 N/mm² and Poisson ratio 0.3.
All bricks are trilinear. Each strut end attaches through a 3 × 3
node footprint. A graph of shared quadrilateral faces has exactly one
connected component for each size, even with contact excluded.

The bottom end faces are fixed. All upper end faces move vertically by
the same prescribed displacement with zero lateral displacement. Normal
motion is restrained at the four exterior plate edges. The previous
guided example used a spatially varying drive. This experiment uses
uniform compression so that reflection symmetry is available. Contact
remains frictionless at predefined opposing nodes with a fixed x normal.
It does not cover sliding surface search or arbitrary new collisions.

## Training, solve and verification

Each strut reuses the original 42 POD modes, three contact enrichment
modes, harmonic lift and positive 512-of-768 quadrature rule.
The new plate basis comes from a separate 3-tier, 6-strut full FEM
training mesh. It uses both plate tiles along 17 loading states, removes
vertical translation, symmetrizes the fields and augments them by
through-thickness reflection. Fifteen retained modes and a vertical
translation give 16 coordinates per plate tile. The plates retain all
eight quadrature points per brick. Local basis gradients enter the
material tangent directly. The nodal residual is projected for Newton
iterations. Active constraints use Lagrange multipliers.

Both timed solvers exploit the same horizontal mirror symmetry. They
solve one opposing pair across the full height, including all intermediate
plate tiles. For the large lattice this means 20 struts and nine tiles,
reflected into 50 horizontal locations. This is a symmetry-reduced
calculation for the complete physical geometry. It does not measure
the cost of independently evolving 1,000 distinct strut states.

For the 64-strut case we also solved the entire width and depth with
full FEM and no internal symmetry constraints. Across all 33 states
the largest differences from the reflected full FEM solution were
2.21 × 10⁻⁹ mm in displacement and 1.23 × 10⁻¹² N in pair force.
For both sizes we merged all reflected meshes and reintegrated forces
on every element at every state, including the interface nodes.
The checks use all Gauss points for full FEM and the sampled rule and
projected residual for DD-FEM. The code checks interface continuity,
contact admissibility, force balance and connectivity. See
[64-strut validation](independent64.json), [64-strut audit](audit64.json)
and [1,000-strut audit](audit1000.json).

## Matched measurements

| Symmetry-reduced cycle | 64 struts | 1,000 struts |
|---|---:|---:|
| FEM unknowns before contact | 8,091 | 21,789 |
| DD-FEM unknowns before contact | 408 | 1,044 |
| FEM time | 1.836 s | 6.305 s |
| DD-FEM time | 0.679 s | 1.640 s |
| Speedup | 2.70× | 3.85× |

[Two trials in reverse orders](timings.json) used single-threaded BLAS.
The reported ratio divides median cycle times. Timers include trial
maps, local gradient setup, all 33 equilibrium solves, line searches,
contact updates and recovery of the representative fields. Shared
geometry, compilation, training, file output, whole-domain expansion,
auditing and rendering are excluded. The independent full-width run
is a validation check and is excluded from the speedup calculation.

| Error against FEM at 6% | 64 struts | 1,000 struts |
|---|---:|---:|
| Global displacement | 0.02676% | 0.00749% |
| Local strut displacement | 0.11667% | 0.08445% |
| Plate displacement | 0.00454% | 0.00119% |
| Reaction | 0.01491% | 0.01482% |
| Contact multiplier vector | 0.02677% | 0.02536% |

Global displacement uses unique physical mesh nodes. Local displacement
subtracts each strut's mean lower-face displacement before taking the
relative Euclidean norm across struts. In the ten-tier stack, much of
the global displacement is translation of the upper tiers. Local error
is therefore a useful separate measure. It exceeds the earlier guided
model's 0.03210% value under different loading and supports. All 33
contact masks matched full FEM at both scales. At first contact the
1,000-strut multiplier vector error was 0.21737%.

The stability test ties each active node pair's normal increments
and searches the full-order representative tangent for a negative
Rayleigh quotient. Positive sampled values cannot exclude other
instabilities or establish a precise critical strain. See the
[four-tier](stability4.json) and [ten-tier](stability10.json) checks.

## Reproduce

From contact/self_contact, use Python, NumPy, SciPy, Pillow, FFmpeg
with libx264 and a C99 compiler. The archived strut basis and rule are
in results/rows3_m2 and its optimized subdirectory.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmark_continuum.py --train --full64
python stability_continuum.py
python benchmark_solid_eqp.py
python check_solid_eqp.py
python animate_continuum.py
```

Without the two flags, the benchmark reuses the saved plate basis and
checks the existing full-width reference if present. To recheck archived
fields alone run `python check_continuum.py`. Files with suffix 4 or 10
contain representative fields indexed by tier count. The mesh archives
contain shared coordinates x, connectivity e, contact pairs, tile node
maps ids and displacement reflection signs sign. The movie renders
exterior faces from that topology and interpolates motion between
computed states. The close-up shows the outer cross-section of a
top-tier pair. Its force sums all active nodes on that pair.
