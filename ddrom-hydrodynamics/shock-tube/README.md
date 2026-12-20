# 1D Sod shock tube with POD and autoencoder DD-FEM

The full-order problem solves the nonlinear compressible Euler equations. The animation compares a linear POD basis and a shallow nonlinear autoencoder at the same reduced dimension. Both use the same 16 local training tubes, 4,096-cell mesh, 128 elements of 32 cells, eight coordinates per conserved field and 1,440 time steps. The green autoencoder curve stays closer to a single downward density jump. The orange POD curve exhibits repeated rises and falls around the fronts.

![Density, velocity and pressure evolve on the Sod tube for full DG, POD DD-FEM, autoencoder DD-FEM and the exact solution. Moving density close-ups follow the contact and shock.](results/sod.gif)

Removing a diaphragm at the center of the tube sends a rarefaction to the left and a contact and shock to the right. Density jumps across both right-going waves. Pressure and velocity stay continuous across the contact. The initial states are (density, velocity, pressure) = (1, 0, 1) on the left and (0.125, 0, 0.1) on the right, with heat-capacity ratio 1.4.

### Ringing in the animated runs

The close-ups follow the exact contact and shock in windows extending 0.035 tube lengths on each side. To measure ringing, sum the absolute density changes across a window, subtract the magnitude of its end-to-end change, and divide by the exact density jump. A monotone transition scores zero. The autoencoder had lower ringing at **both waves in all 21 saved frames** from time 0.10 through 0.20.

| Animated model | Mean contact ringing | Mean shock ringing | Final shock width, fine cells (90%–10%) | Final mean relative L1 error |
|---|---:|---:|---:|---:|
| POD DD-FEM | 1.451 | 0.323 | 15.10 | 3.026% |
| Autoencoder DD-FEM | 0.169 | 0.060 | 7.77 | 0.361% |

At this setting the autoencoder reduces ringing by **88% at the contact** and **81% at the shock**. Its shock also spans fewer fine cells. A small contact overshoot remains visible at time 0.2, where the autoencoder density reaches 0.4359 and the exact plateau is 0.4263. The POD basis was fitted on the same training snapshots as the selected 12-unit rational decoder. The full DG(0) reference uses 2,160 steps. [Inspect the final frame](results/sod-final.png) · [Per-frame measurements and model settings](results/sod-ringing.json).

## Speed versus accuracy

![Measured Sod configurations and the three method fronts. The left panel uses analytic Riemann error and the right panel uses error against fine DG on the same grid.](results/sod-method-fronts.png)

The accuracy reference changes which solver is fastest at a given error. Both panels use the same seven interleaved timings and the same 4,096 output cells. Faint markers show all 619 qualifying coarse DG, POD and AE configurations (194, 48 and 377, respectively). Lines join the nondominated points within each family. Farther right is faster and lower is more accurate. Open markers identify the fastest settings at or below 0.30% for each reference.

| Error reference at t = 0.2 | Fastest coarse DG at ≤0.30% | Fastest POD | Fastest AE | Coarse front points beaten by POD | By AE | By both |
|---|---:|---:|---:|---:|---:|---:|
| Analytic Riemann solution | 9.98× | 10.62× | 19.68× | 23 / 51 | 44 / 51 | 23 / 51 |
| Fine DG(0), 4,096 cells and 2,160 steps | 18.81× | 22.09× | 12.16× | 19 / 32 | 20 / 32 | 17 / 32 |

A coarse point is beaten only when **one configuration** of the competing method has both strictly lower mean error and strictly shorter median time. Seven analytic-reference coarse points and ten fine-DG-reference points are unbeaten by either DD-FEM family. For example, at a 0.25% analytic error budget, coarse DG reaches 5.25× and POD reaches 4.63×. These measurements leave the target of superiority across the full sweep unmet.

The [configuration table](results/sod-reference-points.csv) gives both errors, patch sizes, ranks or latent dimensions, times and quartiles, keyed to the [individual trials and model settings](results/ae-tuning-pareto.json). The [coarse-front matches](results/sod-front-matches.csv) list the fastest qualifying POD and AE configuration for each point. A blank ID means the sweep found no qualifying configuration. The IQR flag is true when the faster model’s upper timing quartile is below the coarse model’s lower quartile. Of the 44 analytic-reference AE matches, two have overlapping quartile intervals. These are comparisons of observed medians on this tube.

### Operating points against the analytic solution

| Fastest run at or below 0.30% | Native discretization | Evolving unknowns | Time steps | Mean error | Median runtime | Speedup |
|---|---|---:|---:|---:|---:|---:|
| Full DG(1) | 512 linear elements | 3,072 | 480 | 0.2978% | 17.54 ms | 9.98× |
| POD DD-FEM | 512 learned elements, 8 native cells each | 3,072 | 440 | 0.2996% | 16.50 ms | 10.62× |
| Autoencoder DD-FEM | 512 learned elements, 4 native cells each | 1,536 | 400 | **0.2796%** | **8.90 ms** | **19.68×** |

The POD element is slightly faster than linear DG at this target. The autoencoder advances half as many unknowns and takes fewer steps, finishing **1.85× faster than POD**. Most of its improvement over the earlier autoencoder came from the mesh and step-count search. The default rational gate on the new grid already reached 19.03× at 0.2814% error. Switching off the learned gate at the same setting raised error to 0.3438%, above the target.

The contact profile depends on the choice of operating point. In these fastest qualifying runs, the 400-step autoencoder reaches a density of 0.4771 near the contact at time 0.2, while the 440-step POD reaches 0.4274. The exact plateau is 0.4263.

| Allowed mean error | Fastest full DG | Fastest POD DD-FEM | Fastest autoencoder DD-FEM |
|---|---:|---:|---:|
| 0.15% | 2.36× | 2.82× | 6.47× |
| 0.25% | 5.25× | 4.63× | 14.11× |
| 0.50% | 13.68× | 13.20× | 29.50× |
| 1.00% | 25.99× | 28.60× | 40.97× |

**Measurement.** For each reference, error is the equally weighted mean of the final relative spatial L1 errors in density, velocity and pressure at time 0.2. Each field is normalized by its own reference norm. All methods return 41 outputs on the same 4,096 cell centers. Speedup divides the fine DG(0) median (4,096 cells, 2,160 steps, 175.13 ms) by each solver’s median over seven interleaved single-thread runs on Apple silicon. The piecewise-constant DG(0) reference has 0.4262% mean error. The coarser DG(1) run in the table resolves a slope within each element and meets the tighter target. Timings include reconstruction and checks and exclude offline training and plotting.

Of 812 configurations, 774 passed the rollout checks. The 135 gate-off controls are separate ablations. The 20 DG runs on the full 4,096-cell mesh are recorded in the table and excluded from the coarse front. The additional fine-DG errors come from replaying the successful configurations with the archived weights and checking their analytic errors field by field. The replay uses the published timings. The global Sod trajectory is held out from local training and is used to compare configurations in this sweep. The earlier [element-size and rank sweep](results/element-size-pareto.json) tested POD ranks 2, 3, 4 and 8 per conserved field. The final timing campaign retained its analytic-front POD candidates, all rank 2. The fine-DG counts therefore describe this retained set. The final campaign also measured DG(0), DG(1) and autoencoders with 1, 2, 4 or 8 means per field. The autoencoder curve pools the earlier, default and locally tuned learned decoders. Gate-off controls have their own results in the benchmark data. [All settings, per-field errors and individual timings](results/ae-tuning-pareto.json).

## From local training to the global solve

1. **Generate local data.** Solve independent 512-cell shock tubes with varying gas states and diaphragm locations. Keep the central 256 cells at 17 times per tube. For the animation, four tubes each supply examples of general Riemann problems, moving contacts, isolated shocks and a broader range of initial states. At the 0.30% analytic error target, the POD model used the 16 original Riemann problems and the autoencoder used 64 tubes across the four families. [View the original training tubes](results/training-cases.png).
2. **Train one reusable element.** In the animation, POD retains a constant and seven trained spatial modes per field. The autoencoder stores eight subgroup means per field and fits a shared front profile, shifting it within each subgroup to preserve its mean. At the 0.30% analytic error target, the POD element uses a constant and one odd mode on an eight-cell block. The four-cell autoencoder uses one mean per field and a 16-unit SiLU gate.
3. **Assemble and advance.** Tile the global tube with copies of the trained element. Neighboring elements reconstruct their traces and share a single numerical flux with opposite signs in their balances. POD advances the projected equations with a limited two-stage Runge–Kutta update. The autoencoder uses a half-step face prediction and advances the means from the boundary fluxes. [Element implementations](continuous_elements.py).

**Why one latent mean?** The tuning study screened 238 fits and tested one, two, four and eight means per field. Increasing the dimension improved accuracy on held-out local tubes, but the global Sod error could rise and subgroup flux evaluations added cost. The fastest autoencoder at the 0.30% target used just one mean per field. [Latent-dimension results and gate comparisons](STUDIES.md#what-latent-dimension-changes) · [Local training and global assembly animation for the original POD example](results/local-to-global.gif).

## Assembly of the tuned elements

![One independent local training tube and its retained section, two learned element shapes, the shared flux at one global interface, and the final decoded density.](results/sod-tuned-assembly.png)

At the 0.30% analytic error target, the training panel shows a density snapshot from a tube with randomized left/right gas states, a varied diaphragm position and transmissive ends. Colored intervals mark examples of the eight- and four-cell supports extracted from the central 256 cells. The sampled conserved fields are density, momentum and total energy. POD fits a constant and an odd spatial mode per field from 16 local tubes. The AE encodes each field by its four-cell mean and uses a 16-unit SiLU gate trained on 64 tubes to blend mean-preserving profiles.

Both methods assemble 512 elements on the unit interval. The highlighted face at x = 350/512 joins elements 350 and 351 (numbered from one). Their reconstructed traces define one numerical flux. It enters the two element balances with opposite signs. The POD solver uses a two-point Gauss rule for its modal volume term and advances 3,072 coefficients with a limited two-stage Runge–Kutta update. The AE solver evaluates reconstructed face states and advances 1,536 means with half-step face prediction. Both use Numba-compiled stepping kernels and the same contact-corrected numerical flux. The plotted final densities are decoded on the common 4,096-cell grid. These are the two configurations in the analytic-target table. The opening animation instead compares models at equal dimension.

## Reproduce the figures

From this directory, using Python 3.11, create the environment and render the figures from the saved benchmark and trained weights.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python visualize.py
```

The renderer regenerates the local POD basis from the decoder's training corpus, advances both reduced models and the fine DG reference, and writes the animation, final frame and ringing measurements. It also renders the tuned assembly figure and both Pareto panels from the published results. To independently replay the sweep and rebuild both comparison CSVs using the saved timing campaign, run `python compare_sod_references.py`, then `python visualize.py`. To repeat the local model search and timing sweep, run `python tune_autoencoder.py`, then `python benchmark_tuned_autoencoder.py`, `python compare_sod_references.py` and `python visualize.py`. [Full study and reproduction details](STUDIES.md) · [Tuned decoder weights](results/ae-tuning-weights.npz).
