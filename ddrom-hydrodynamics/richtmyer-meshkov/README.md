# Richtmyer–Meshkov instability on a 4 × 1 domain

A Mach 1.35 shock crosses a perturbed interface between fluids with initial density ratio 2.5. The example solves the nonlinear compressible Euler equations with an advected heavy-fluid mass fraction. The streamwise boundaries are post-shock inflow and transmissive outflow. The transverse direction is periodic. DG(0) uses Cartesian cells, HLLC face fluxes and SSPRK2 at CFL 0.50. All solver comparisons materialize the same 105 full-domain outputs through t = 5.2.

## Moving interface

![The fine DG, coarse DG, POD DD-FEM and autoencoder DD-FEM heavy-fluid fraction through t = 5.2, with a synchronized view of the interface.](media/rmi.gif)

The animation uses the development case. Both accurate DD-FEM runs reproduce the 768 × 192 DG fold. The 576 × 144 coarse run has no persistent fold. Finer DG refinement changes both the onset and the extent of the fold. [Animation, rendering commands and source records](media/README.md)

## Local training and global assembly

![A 4 × 4 training tile drawn from a 528 × 192 donor, assembled into a 768 × 192 solve with a shared HLLC face flux.](media/workflow.png)

Eight independent donors on 2.75 × 1 domains provide 4 × 4 tiles at the target cell spacing. Two validation and two test parents are split before sampling. The five conserved fields are density, both momenta, total energy and heavy-fluid mass. Each tile map retains five means and three analytic directions in addition to the learned coordinates. The production comparisons sweep 60, 64 and 68 learned directions. The hybrid autoencoder adds a four-unit rational residual decoder to the fixed linear projection. [Training origins and parameters](benchmark/runs/rmi_dg_fine_20261225/donors/manifest.json) · [POD checkpoint record](benchmark/runs/rmi_dg_fine_20261225/models/t04-r068/model.json) · [Autoencoder checkpoint record](benchmark/runs/rmi_dg_fine_20261225/models/t04-r068-ae4-continued/model.json)

The 4 × 1 mesh assembles 9,216 tiles. Neighboring tiles exchange the same oriented HLLC flux with opposite signs. The solvers vary axial grouping, transverse trial spaces, face sampling and support selection. The most compressed variants use the frozen tile maps at startup and advance shared reduced conserved means thereafter. Some restore additional fine-scale fields with donor-trained or analytic lifts. All methods use the two repeated transverse periods and the same timestep rule. [Frozen configurations and runtime source hashes](benchmark/case.json)

## Accuracy and speed

The fourth held-out global case independently draws the Mach number, heavy density, perturbation amplitude, shock location and interface location from the donor problem's parameter ranges. The comparison covers 104 frozen POD and hybrid autoencoder configurations, ten coarse DG meshes, and fine DG at 768 × 192. Each row has three fresh-process repeats on one Apple Silicon CPU thread. The matched fine DG median was 8.298116 s. Timed work includes native evolution, reconstruction, and writing both periods into the complete in-memory output arrays. Setup, training, diagnostics and filesystem output are outside online time. [Frozen parameters and method inventory](benchmark/campaign4.json) · [Reproduction instructions](CAMPAIGN4.md)

![All measured POD DD-FEM, hybrid autoencoder DD-FEM and coarse DG points and their six Pareto fronts on the fourth held-out case.](results/fourth-heldout/pareto.png)

Errors are relative trapezoidal space–time L² discrepancies against the held-out fine DG trajectory. Vorticity is differentiated on each native mesh before conservative overlap transfer. Mixing-layer concentration uses the fine tracer mask (0.05 ≤ Y ≤ 0.95). Interface amplitude measures the mode-two coefficient of the integrated tracer deficit. The plot divides the matched fine DG time by the candidate's median. The front-only view keeps the original 8.245349 s fine DG timing for comparison with earlier Pareto studies. [Fronts with the fixed fine timing](results/fourth-heldout/pareto-fronts-fixed.png) · [All measurements](results/fourth-heldout/all_points.csv)

Each DD-FEM family strictly beat all ten coarse DG points in all six metrics. For every comparison, at least one configuration had lower error and a slowest repeat that was faster than the quickest coarse repeat. Configurations can vary by metric. The moving-fan harmonic velocity lift beat 96 × 24 DG in vorticity. A separate conservative tracer lift beat both 96 × 24 and 128 × 32 DG in mixing-layer concentration. The first comparison below uses the harmonic lift and the second uses the tracer lift. [Strict comparisons](results/fourth-heldout/coverage.csv) · [Independent audit](results/fourth-heldout/independent-audit.json) · [Reduced lift details](VORTICITY.md)

| Configuration | Median online time | Vorticity error | Mixing-layer concentration error |
| --- | ---: | ---: | ---: |
| 96 × 24 coarse DG | 19.529 ms | 73.129% | 39.611% |
| 128 × 32 coarse DG | 44.944 ms | 67.142% | 36.719% |
| Moving-fan POD DD-FEM | 17.759 ms | 59.560% | 78.968% |
| Moving-fan hybrid autoencoder DD-FEM | 17.966 ms | 59.560% | 78.968% |
| Tracer-lift POD DD-FEM | 17.273 ms | 99.643% | 20.974% |
| Tracer-lift hybrid autoencoder DD-FEM | 17.218 ms | 99.643% | 20.974% |

The fast lifts use the learned tile maps at startup and a shared reduced closure during later evolution. The accuracy-oriented c18 variants from both families reproduce the fine DG persistent fold masks and terminal branch cells at about 5.8× speedup, with 1.264% vorticity error. The fast lifts miss that fold.

An earlier independent case had a close density comparison against 96 × 24 DG. All 30 confirmation pairs favored coarse DG, with medians of 18.635 ms and 25.417 ms for the qualifying hybrid autoencoder. [Earlier Pareto comparison](results/heldout/pareto.png) · [Paired confirmation](results/confirmation/result.json)

## Full DG refinement

The development-case study separated mesh and timestep refinement through t = 5.2. Refining 768 × 192 to 1536 × 384 changed vorticity by 32.19% and mixing-layer concentration by 26.16%. Persistent fold onset changed from 4.70 to 2.25 and terminal folded height from 0.0625 to 0.34375. Halving the timestep at 1536 × 384 changed all six measured quantities by at most 0.0353%. Solver errors and fold matches above therefore describe the specified discrete comparison. [Mesh and time plots](results/refinement/convergence.png) · [Fold histories](results/refinement/folds.png) · [All refinement measurements](results/refinement/discrepancies.csv)

## Reproduce

Use Python 3.11 or newer, a C11 compiler, and the packages in [requirements.txt](requirements.txt). Run these commands from this example directory with a fresh output path. The fourth-case sweep archives the fine trajectory and retains all timing and score receipts.

```sh
python -B benchmark.py smoke
python -B benchmark.py compile
python -I -B campaign4.py verify
python -I -B campaign4.py sweep --output rmi-fourth-replay
python -B media/render.py --verify media
```

Use `python -B benchmark.py sweep --output rmi-earlier-replay` for the earlier comparison. That sweep writes several GB of trajectory and diagnostic data. [Fourth-case output and timing details](CAMPAIGN4.md)

To regenerate all six full DG refinement trajectories, including the benchmark-resolution control, use fresh output directories.

```sh
r=benchmark/runs/rmi_pr_preflight/convergence
python -B "$r/run_refinement.py" --output rmi-refinement \
  --case 384 .125 --case 768 .50 --case 768 .25 --case 768 .125 \
  --case 1536 .50 --case 1536 .25
python -B "$r/compare_refinement.py" --runs rmi-refinement \
  --output rmi-refinement-report --replay-baseline
```
