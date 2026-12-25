# 1D Sod shock tube with POD and autoencoder DD-FEM

[Latest 64-element comparison and full Pareto gate](#64-element-dg1-comparison)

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

![Original measured analytic Pareto fronts and the detail around 0.30% error.](results/sod-analytic-fronts.png)

The original plot above preserves the measured fronts and their 0.30% zoom. At that analytic error budget, coarse DG reached 9.98×, POD DD-FEM 10.62× and autoencoder DD-FEM 19.68×. Their respective errors were 0.2978%, 0.2996% and 0.2796%. [Original plot and renderer](https://github.com/llnl/bu-nm-rom/blob/3e5e734e7b592caad93411580366d81e3834ea45/ddrom-hydrodynamics/shock-tube/visualize_pareto.py).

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

### Recovery of the native DG update

The discrete control uses 64 cells on the unit interval, grouped into 16 four-cell elements. The POD control completes two donor-fitted modes to an orthonormal basis and evaluates every native flux. The autoencoder control retains four subgroup means per field, evaluates the shared flux using adjacent decoded cell averages, and advances those means with the same SSP-RK2 update as native DG(0). At full rank POD uses the native stage policy. At reduced rank it limits the modal fluctuation for positivity and bounds.

On a smooth nonuniform Euler state and on Sod, both controls recover the native residual and physical boundary fluxes. Across nine saved states from 96 independent steps to time 0.12, the largest conserved-field discrepancy was 4.0 × 10⁻¹⁵. These checks cover the cell-average formulations. The historical continuous POD has a separate affine-mode regression against DG(1). The historical autoencoder evaluates physical face traces and uses a Hancock predictor. The recovery report isolates its face and time-update differences on the same 64-cell cases. [Recovery measurements](results/sod-full-recovery.json) · [Runnable regression](verify_sod_recovery.py).

![Assembly of 64 four-cell tiles and density after the independent reduced solves, alongside snapshot and rollout errors at different ranks.](results/sod-rank-recovery.png)

The rank study holds the native grid, coupling, donor weights and time steps fixed. Each tile encodes density, momentum and energy by POD coefficients or conservative subgroup means. Adjacent tiles decode their edge cells and exchange a single flux with opposite signs. The left panel shows the assembled density for two coordinates per field. At rank two, decoding the final native snapshot gives 0.104% mean error for POD and 0.054% for AE. Starting from the initial condition and advancing independently raises those errors to 0.279% and 0.189%, respectively. [Per-rank measurements](results/sod-rank-recovery.json).

### Remeasuring the unresolved coarse-DG points

![All measured Sod configurations and nondominated fronts in the follow-up timing campaign, using analytic and fine-DG errors.](results/sod-local-fronts.png)

The follow-up reruns all 619 eligible historical configurations and the fine reference alongside new candidates. All solvers return 41 full fields on 4,096 cells through time 0.2. Seven warmed runs in shuffled order on a single Apple silicon CPU thread include reconstruction, admissibility checks and conservation accounting. Setup, compilation, offline training and plotting are outside the timer. Each speedup uses the fine-DG median from this campaign. The model weights were frozen before the sweep. The global Sod problem was used to investigate the remaining gaps, so the results describe this tube.

The fine DG(0) timing baseline was 235.16 ms. All 1,095 eligible configurations completed seven runs. The gate asks whether one DD-FEM family beats every coarse-front point across both references. Neither family passed.

| Reference | Coarse-front points | Beaten by POD | Beaten by autoencoder |
|---|---:|---:|---:|
| Analytic Riemann | 53 | 30 | 50 |
| Fine DG(0) | 27 | 14 | 23 |

At the most accurate point on the fine-DG coarse front, both DD-FEMs achieved strictly lower error in less time. The quartile intervals are separated from the coarse interval for both comparisons.

| Configuration | Fine-DG mean error | Median time | Timing IQR |
|---|---:|---:|---:|
| DG(1), 1,024 elements, trace fraction 0.875, 600 steps | 0.14855% | 50.90 ms | 45.60–52.94 ms |
| POD, 512 eight-cell elements, two coordinates and one sampled interior flux, 440 steps | 0.12474% | 25.38 ms | 21.61–28.74 ms |
| AE, 512 elements, four-cell donor, one mean, trace fraction 0.875, 320 steps | 0.14618% | 12.44 ms | 11.61–13.83 ms |

Three fast coarse runs still lack an autoencoder witness on both references. Their median times span 3.99–4.31 ms. A fourth coarse setting, DG(1) with 256 elements and 240 steps, also lacks an autoencoder witness on the fine-DG comparison at 0.27471% error and 10.27 ms. These are the four remaining points for the family closest to passing. Coverage counts use medians and include close calls where timing quartiles overlap.

**POD.** The cell-average rank study projects the DG(0) residual onto the trained local modes. The batched two-coordinate cell-flux model advances the mean and a trained odd mode in compiled RK2 blocks. It keeps either every interior flux or one representative flux, lumping the positive mode differences as weights. A separate continuous POD model integrates the interpolated odd mode over each requested output bin and uses a two-point Gauss volume rule. The sweep tests direct output and expansion from native bins. The 2,048-element transfer reuses the shape learned on four- or eight-cell supports at a smaller physical scale. Its 12,288 evolving coefficients equal the fine DG(0) unknown count.

**Autoencoder.** The cell-average variant advances one or two conservative subgroup means per field using native cell fluxes and RK2. The continuous variant advances one mean per field using a locally trained gate that blends a limited slope with a shifted sigmoid profile. It uses half-time face prediction and reconstructs either native bins or the common output bins. For both continuous DD-FEMs the interface study moves reconstructed face states toward their element means before evaluating a shared flux. Coarse DG(1) receives the same trace and step-count options. The DG(0) sweep includes very small meshes to test the low-cost endpoint.

[Configuration table](results/sod-local-points.csv) · [Solver settings, input hashes, field errors and individual timings](results/sod-local-campaign.json) · [Strict dominance witnesses for each coarse point](results/sod-local-matches.csv).

### Autoencoder endpoint study

![Full Sod comparison after the targeted autoencoder study. Both panels use seven interleaved timings and show every eligible configuration.](results/sod-ae-endpoints-fronts.png)

This study follows the three fast DG(0) configurations and the 256-element DG(1) configuration at 0.27471% fine-DG error. It remeasures every previous candidate and adds competing coarse models on the new meshes and time grids. Speedups use a fresh 4,096-cell DG(0) median. Each method runs on one thread after setup and compilation. The separate 32-pair timing check alternates which solver runs first in a balanced randomized order. The original plots above retain their published measurements.

All 1,667 eligible configurations completed seven timings, alongside a 236.67 ms fine reference. The autoencoder beat 69 of 70 coarse-front points against the analytic solution and 35 of 36 against fine DG. **The gate failed in this sweep.** On both references, the same eight-element DG(1) run finished in 0.449 ms. The fastest more accurate AE took 0.463 ms and won 10 of 32 paired retimings.

| Original target, scored against fine DG | Coarse error | AE error | Coarse median | AE median | Paired trials faster for AE |
|---|---:|---:|---:|---:|---:|
| 64-cell DG(0), 40 steps, standard flux | 9.21125% | 8.55733% | 0.652 ms | 0.513 ms | 18 / 32 |
| 64-cell DG(0), 80 steps, standard flux | 9.19586% | 8.55733% | 0.712 ms | 0.513 ms | 31 / 32 |
| 64-cell DG(0), 80 steps, contact correction | 9.19286% | 8.55733% | 0.754 ms | 0.513 ms | 28 / 32 |
| 256-element DG(1), 240 steps, trace fraction 0.875 | 0.27471% | 0.24774% | 8.577 ms | 4.643 ms | 32 / 32 |

For the fast targets, the AE advances 16 elements over 20 steps. Its time advantage over the 40-step DG(0) control was marginal in the paired check. Its fine-DG error averaged over the 40 positive output times was 18.62%, versus 13.96–14.02% for the three controls. At the tighter target, the AE advances 320 elements over 160 steps. Its time-averaged error fell from the control's 0.874% to 0.721%. The gate scores final-time errors. Across the full sweep, 59 analytic-reference points and 25 fine-DG-reference points had an AE witness with separated timing quartiles.

The same frozen local gates advance one mean per conserved field. On small meshes, a compiled loop advances the native means, saves their decoded cell averages and integrated boundary loads, and interpolates both in time when a run uses fewer than 40 steps. Each autoencoder decode supplies both the native bin averages and the face states for its next Hancock step. Every run returns all 41 full fields on the 4,096-cell grid. The same temporal interpolation and compiled stepping are available to the batched DG(0), DG(1) and continuous POD controls. The shared output routine checks each distinct decoded cell for positive density and pressure and integrates its volume before writing it to the common grid.

Around the 0.27471% point, 320- and 384-element meshes allow finer changes in cost than doubling the element count. Overlap integration conservatively maps nonnested meshes to and from the common grid. The autoencoder uses the same Hancock predictor and tests a separate face contraction for material contacts, detected from local density, pressure and velocity jumps. DG(1) also tests the uniform contraction factors. The gate evaluates final error, and the target table separately reports the average field error over all 40 positive output times.

![Local donor supports and final assembled density for the autoencoders used at the fast and fine-error targets.](results/sod-ae-endpoints-assembly.png)

[Four original controls and the fastest more accurate AE for each](results/sod-ae-endpoints-targets.csv) · [Independent 32-pair timing checks](results/sod-ae-endpoints-confirmation.json) · [Full gate](results/sod-ae-endpoints-matches.csv) · [All eligible points](results/sod-ae-endpoints-points.csv) · [Configurations and individual timings](results/sod-ae-endpoints-campaign.json).

### Eight-element DG(1) comparison

**The autoencoder beats the eight-element, eight-step DG(1) target on both references.** An independent 21-repeat sweep timed all 1,752 candidates and the fine DG reference in a fresh order. The autoencoder beat 52 of 53 coarse-front points against fine DG and 75 of 76 against the analytic Riemann solution. The fastest more accurate autoencoder at the remaining 64-element DG(1) point took 0.3863 ms, versus 0.3851 ms for DG. In 128 balanced pairs DG was faster every time, with a median advantage of 9.4 µs. That sweep failed the full gate.

| Solver | Final error vs. fine DG | Final error vs. analytic | Median runtime, 21 repeats | Paired runs faster than target DG |
|---|---:|---:|---:|---:|
| Target DG(1), 8 elements, 8 steps | 15.8191% | 16.2201% | 0.2485 ms | — |
| AE, 16 elements, 8 steps, rational gate, one bin | 11.1638% | 11.5588% | 0.1967 ms | 126/128 |
| AE, 16 elements, 8 steps, SiLU gate, two bins | 9.5961% | 9.9870% | 0.2196 ms | 124/128 |
| Remaining DG(1), 64 elements, 32 steps | 3.1092% | 3.5128% | 0.3851 ms | — |
| Fastest more accurate AE for that DG, 64 elements, 32 steps | 1.9305% | 2.3267% | 0.3863 ms | 0/128 |

The one-bin model also reduced fine-DG error averaged over the 40 positive output times from 31.83% to 20.43% at the eight-element target. The 40-step DG(0) point identified in the seven-repeat sweep was covered in the independent sweep, with the previously identified AE faster in 123 of 128 pairs. Direct checks at two 32-element DG(1) settings favored DG over the tested AE matches despite their lower sweep medians. [Full gate](results/sod-ae-small-confirmatory-matches.csv) · [Target errors and trajectory averages](results/sod-ae-small-confirmatory-targets.csv) · [Individual paired timings](results/sod-ae-small-confirmatory-confirmation.json) · [All measured configurations](results/sod-ae-small-confirmatory-campaign.json).

![Accuracy versus speedup for all configurations in the 21-repeat Sod comparison.](results/sod-ae-small-confirmatory-fronts.png)

![Local four-cell donor patches, shared fluxes and assembled density for the two autoencoder targets.](results/sod-ae-small-confirmatory-assembly.png)

For the nonlinear Sod problem, the small autoencoder advances one conservative mean for each of density, momentum and total energy per element. The four-unit rational gate was trained on four-cell patches from 64 independent local donor tubes. At each shared face it blends a limited linear reconstruction with a conservative sigmoid, then a Hancock half-step predicts both states for a single numerical flux. With one output bin per element, the cell average is exactly the evolved mean. Only the two face states need the learned reconstruction. The sweep also includes two- and four-bin output and the frozen SiLU gates. The short-run solvers all use the same compiled restriction of the initial field and return all 41 full fields on 4,096 cells.

The seven-repeat sweep retained all 1,667 earlier candidates and added 85 small autoencoders. The fastest AE below the eight-element, eight-step DG(1) error used 16 elements, four output bins per element and eight steps. Against fine DG it reduced final error from 15.8191% to 10.0446% and median runtime from 0.3135 to 0.2360 ms. It was faster in 27 of 32 balanced pairs. The full gate still missed the eight-element, 40-step DG(0) control on both references. Its sweep median was 0.2245 ms versus 0.2304 ms for the fastest more accurate AE, although that AE was faster in 30 of 32 paired trials. [Seven-repeat curves](results/sod-ae-small-fronts.png) · [Full gate](results/sod-ae-small-matches.csv) · [Raw timings and parameters](results/sod-ae-small-campaign.json) · [Paired timings](results/sod-ae-small-confirmation.json).

### 64-element DG(1) comparison

**The autoencoder passed the full Pareto gate.** Across 1,979 eligible configurations it beat all 48 coarse-front points against fine DG and all 73 against the analytic solution in both final error and median runtime. POD covered 19/48 and 42/73, respectively. At 36 fine-DG points and 61 analytic-reference points, at least one lower-error AE had a timing upper quartile below DG’s lower quartile. At each remaining point a lower-error AE was faster in at least 102 of 128 independent paired runs. The full 4,096-cell DG(0) reference took 171.01 ms. Nine additional configurations produced inadmissible states (four DG, three AE, two POD) and their rejection reasons appear in the raw campaign.

| 64-element solver | Mean final error vs. fine DG | Mean final error vs. analytic | Median runtime, 21 repeats | Paired runs faster than DG |
|---|---:|---:|---:|---:|
| DG(1), 32 steps | 3.10919% | 3.51276% | 0.40425 ms | — |
| Original SiLU gate, 32 steps | 1.93051% | 2.32666% | 0.40771 ms | 48/128 |
| Tabulated SiLU gate, 32 steps | 1.93051% | 2.32666% | 0.36413 ms | 106/128 |
| Compact rational gate, 40 steps, trace fraction 0.9375 | 1.89411% | 2.30358% | 0.35867 ms | 98/128 |
| Compact rational gate, 28 steps | 2.37566% | 2.76881% | 0.31512 ms | 127/128 |

The tabulated gate also beat the direct SiLU implementation in 119 of 128 head-to-head runs, with a 24.7 µs median saving. Against coarse DG it reduced the fine-DG error averaged over all 40 positive output times from 7.410% to 5.899%.

![Timing differences in 128 paired full rollouts at the 64-element DG target, with errors and win counts.](results/sod-dg64-timings.png)

This sweep revisits the 64-element DG(1) run with two output bins per element and 32 time steps on the nonlinear Sod tube. The matched autoencoder uses the same four-cell donor fit, 16-unit SiLU network, one mean per conserved field, 64 elements and 32 steps as the earlier 1.93051% fine-DG result. A cubic Hermite table replaces the scalar SiLU evaluation on [−16, 16], with the direct formula outside this interval. The weights and shared Hancock flux update are the same. On a 32,001-point activation check the largest absolute difference was below 2.1 × 10⁻⁸. The largest difference in the 41 full conserved fields between the direct and tabulated versions was below 1.4 × 10⁻⁹.

A second DD-FEM uses the four-unit rational gate trained on 64 independent donor tubes. The step-count and trace-fraction sweep includes matched coarse DG and POD controls. All methods return 41 solution fields on the 4,096-cell grid. Every configuration in the previous confirmatory sweep is replayed against both accuracy references.

![Measured accuracy and speedup for POD, autoencoder DD-FEM and coarse DG on both references.](results/sod-dg64-fronts.png)

![Four-cell donor patches, highlighted shared interfaces and final density on the 64-element assembled tube.](results/sod-dg64-assembly.png)

[Target errors and runtimes](results/sod-dg64-targets.csv) · [Balanced paired timings](results/sod-dg64-pairs.json) · [Full Pareto gate](results/sod-dg64-matches.csv) · [Individual timings, configurations and input hashes](results/sod-dg64-campaign.json).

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

To reproduce the full-order controls, rank study and follow-up timing campaign from this directory, use the same environment and single-thread settings as above.

```sh
python verify_sod_recovery.py > results/sod-full-recovery.json
python plot_sod_reduction.py
python benchmark_sod_recovery.py
python ~/.codex/skills/bu-nm-rom-pr-preflight/scripts/check_pareto_gate.py \
  results/sod-local-points.csv --coarse DG --reduced POD AE --errors fine_mean exact_mean \
  > results/sod-local-matches.csv
```

A blank witness in the last CSV means the checker found no strictly faster and more accurate run from that family. The checker returns status 1 if every DD-FEM family has a missing witness somewhere in the comparison.


To reproduce the autoencoder endpoint campaign and its separate four-control replay, run the following commands with the same environment. Use `python benchmark_sod_endpoints.py --report-only` to rebuild the plot and replay the target configurations using saved timings. Add `--confirm` for a fresh independent timing check.

```sh
python benchmark_sod_endpoints.py
python ~/.codex/skills/bu-nm-rom-pr-preflight/scripts/check_pareto_gate.py \
  results/sod-ae-endpoints-points.csv --coarse DG --reduced POD AE --errors fine_mean exact_mean \
  > results/sod-ae-endpoints-matches.csv
```

The eight-element DG(1) follow-up writes its data and figures under a separate prefix. The replay checks both errors of every configuration from the preceding endpoint study. The timing confirmation alternates DG-first and AE-first order, with 16 pairs in each order.

```sh
python benchmark_sod_endpoints.py --mean-output
python ~/.codex/skills/bu-nm-rom-pr-preflight/scripts/check_pareto_gate.py \
  results/sod-ae-small-points.csv --coarse DG --reduced POD AE --errors fine_mean exact_mean \
  > results/sod-ae-small-matches.csv
```

For the independent confirmatory run, use the same environment and the following commands. It remeasures the entire fixed candidate set in a fresh random order 21 times and uses a new seed for the 128-pair checks. Each pair has one full rollout from each solver, with 64 pairs in each execution order.

```sh
python benchmark_sod_endpoints.py --confirmatory
python ~/.codex/skills/bu-nm-rom-pr-preflight/scripts/check_pareto_gate.py \
  results/sod-ae-small-confirmatory-points.csv --coarse DG --reduced POD AE --errors fine_mean exact_mean \
  > results/sod-ae-small-confirmatory-matches.csv
```

To reproduce the 64-element comparison, run the full sweep in the same single-thread environment. It records 21 randomized timings per admissible configuration. The independent checks record 128 pairs with each solver first in 64 pairs. The activation check also pairs the tabulated autoencoder directly with the same model using the original SiLU formula.

```sh
python benchmark_sod_dg64.py
python ~/.codex/skills/bu-nm-rom-pr-preflight/scripts/check_pareto_gate.py \
  results/sod-dg64-points.csv --coarse DG --reduced POD AE --errors fine_mean exact_mean \
  > results/sod-dg64-matches.csv
```
