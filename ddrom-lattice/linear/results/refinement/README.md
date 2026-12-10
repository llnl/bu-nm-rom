# Mesh refinement in linear lattice compression

**Use 13 coordinates per reduced face for the refined tests.** On a
1,000-cell specimen with four elements across each strut, the 13-coordinate
model had **0.00733% displacement error**, **0.3833% energy-norm error** and
**0.00163% reaction error** in off-center compression. Reusing the original
10-coordinate basis by interpolation gave 0.04146% displacement error and
1.696% energy-norm error. The energy error is the more sensitive test here.

![Force, error and runtime across five mesh densities](refinement.png)

## What was held fixed

Each cell has the [original geometry and material](../../../README.md).
The specimen dimensions, two displacement profiles, loading surfaces and
pin constraints stay fixed as the strut mesh is refined. Each cell has
7m³ solid hexahedra, where m is the number across a strut. The square end
of each strut has 3(m + 1)² displacement degrees of freedom. All loading
surface degrees of freedom are retained. Cell interiors are eliminated
by linear static condensation and recovered after the solve.

Three models isolate mesh and basis effects.

- **Transferred 10** uses bilinear interpolation of the archived 3 × 3
  face modes and orthonormalizes them. No additional training is used.
- **Trained 10** learns four deformation modes on each mesh, in addition
  to the same six rigid motions.
- **Trained 13** uses seven deformation modes and six rigid motions. This
  retains over 99.95% of nonrigid snapshot energy at every resolution.
  At each resolution, 18 loads on the 2³ training lattice supply 216
  interface snapshots. The basis is frozen for the larger specimens.
  No large-specimen field enters the POD. Rank 13 was selected after
  observing the sensitivity of energy error to rank 10.

## Mesh sensitivity and reduction error

The table uses the same 4³ specimen and off-center prescribed compression.
Force is the direct full FEM reaction. Errors compare against full FEM
on the same mesh. The three rightmost columns show relative energy-norm
errors, calculated from the assembled strain energy of the displacement
difference.

| Elements across strut | Full FEM reaction | Trained 13 displacement error | Transferred 10 | Trained 10 | Trained 13 |
|---:|---:|---:|---:|---:|---:|
| 2 | 161.969 N | 0.02032% | 0.713% | 0.713% | 0.293% |
| 3 | 158.530 N | 0.03340% | 1.460% | 1.601% | 0.580% |
| 4 | 156.775 N | 0.02836% | 1.629% | 1.520% | 0.577% |
| 5 | 155.738 N | 0.02545% | 1.598% | 1.452% | 0.567% |
| 6 | 155.053 N | 0.02363% | 1.600% | 1.407% | 0.561% |

Refining from two to six elements decreased reaction by 4.27%. The last
step from five to six changed it by 0.44%. At nodes shared by the two-,
four- and six-element grids, the two- and four-element FEM displacements
differed from the finest mesh by 1.063% and 0.241%, respectively. Under
uniform compression those differences were 0.551% and 0.131%.
These are mesh comparisons. No continuum solution or converged joint
stress has been established. Four elements across a strut is a useful
working point for further tests, with a 1.11% force difference relative
to the six-element mesh for this loading.

## Transfer from eight cells to 1,000 cells

With four elements across the strut, the face dimension falls from 75 to
13. The 10³ specimen contains 448,000 hexahedra and 1,967,497 free nodal
unknowns. The exact condensed system retains 242,497 free coordinates and
the trained reduced system retains 50,297. The two compression tests use
the same basis and factorization.

| 10³ load | Reference force | DD-FEM force | Relative displacement | Relative energy norm | Relative reaction |
|---|---:|---:|---:|---:|---:|
| Uniform | 1,267.515 N | 1,267.538 N | 0.00850% | 0.4295% | 0.00184% |
| Off-center | 976.240 N | 976.256 N | 0.00733% | 0.3833% | 0.00163% |

The [iterative control](../../iterative.py) applies the full Schur
complement without forming a dense global matrix. Its conjugate-gradient
preconditioner uses the 13-coordinate solve plus diagonal scaling. It
retains all face directions and checks the residual after convergence.
The direct and iterative results agreed within 10⁻⁸ in relative displacement,
energy norm and reaction wherever both ran. For 10³, only the iterative
reference ran. Independently reassembling the solid-element forces gave
a free-force norm divided by the constrained-force norm of 3.25 × 10⁻¹¹
for off-center compression.

## Online performance

Fresh time includes geometry, global assembly, factorization or preconditioner
setup, an eccentric solve and reconstruction. Each result is a median of
three runs. Repeated timing uses the median of six solves alternating
between the two loads while reusing the numerical factors. The iterative
method still solves the full interface equations for every load.

| Cells | Elements across strut | Direct FEM | Full condensed CG | Trained 13 | Speedup vs direct | Speedup vs CG |
|---|---:|---:|---:|---:|---:|---:|
| 4³ | 2 | 46.3 ms | 25.4 ms | 16.9 ms | 2.74× | 1.50× |
| 4³ | 3 | 164.0 ms | 37.1 ms | 20.8 ms | 7.89× | 1.79× |
| 4³ | 4 | 558.4 ms | 60.7 ms | 30.8 ms | 18.10× | 1.97× |
| 4³ | 5 | 1,158.5 ms | 105.6 ms | 42.3 ms | 27.38× | 2.50× |
| 4³ | 6 | 3,225.0 ms | 179.5 ms | 58.6 ms | 55.06× | 3.06× |
| 6³ | 4 | 4,104.1 ms | 220.9 ms | 100.6 ms | 40.80× | 2.20× |
| 10³ | 4 | — | 1,249.5 ms | 548.8 ms | — | 2.28× |

For 10³, repeat loads took 23.47 ms with DD-FEM and 732.27 ms with the
full condensed solver, a 31.20× ratio. For 6³ with four elements across
the strut, the repeated timings were 4.51 ms for DD-FEM, 78.00 ms for
direct FEM and 124.49 ms for full condensed CG.

**Offline work matters for one-off simulations.** At four elements across
the strut, cell preparation including condensation took 121 ms, training
75 ms and reduced operator assembly 17 ms. At six elements they took
2.474 s, 0.333 s and 0.126 s. Including all three adds about 2.93 s to
the finest 4³ DD-FEM solve, so its 55× online result applies when the
prepared cell and basis are reused. All online times exclude offline work,
compilation, validation, reaction calculation and file output. Offline
times are single measurements. This run used Apple Accelerate Cholesky.

## Reproduce

From the `ddrom-lattice/` directory, install the dependencies in
[requirements.txt](../../../requirements.txt). Keep the original
[basis archive](../basis.npz) in place. Use a machine with several GiB of
available memory for the larger direct tests.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python linear/check.py
python linear/check_transfer.py
python linear/refinement.py
python linear/check_refinement.py
python linear/plot_refinement.py
```

The [study driver](../../refinement.py) writes only to this subdirectory.
In [study.json](study.json), keys pair the number of cells per side with
the number of subdivisions per cell pitch, three times the number across
a strut. JSON errors are fractions. The locally generated `transfer_10.npz` archive
stores coordinates, reference displacements and reduced displacements
in meters for off-center compression. The [independent checks](../../check_refinement.py)
also validate the original mesh assembly, rigid motions, and exact
full-rank recovery.
