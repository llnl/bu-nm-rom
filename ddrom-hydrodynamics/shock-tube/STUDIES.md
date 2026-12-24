# Sod shock-tube experiments and training details

The follow-up checks discrete full-order recovery, then varies retained coordinates, output reconstruction and interface fluxes. [Rank study](README.md#recovery-of-the-native-dg-update) · [Remeasured fronts and raw timings](README.md#remeasuring-the-unresolved-coarse-dg-points). [Autoencoder endpoint study and four-control replay](README.md#autoencoder-endpoint-study) · [Eight-element DG(1) comparison](README.md#eight-element-dg1-comparison) · [64-element DG(1) comparison and paired timings](README.md#64-element-dg1-comparison).

The [example overview](README.md) shows the current global wave comparison and method-wise Pareto fronts. The [two-reference comparison](README.md#speed-versus-accuracy) pairs the original analytic errors with errors from replay against the fine DG trajectory, using the same archived timing trials. The sections below document the tuning, element-size and earlier baseline experiments. Each timing table uses the reference run for its own experiment.

## Tuning the autoencoder and its latent dimension

The conservative encoder stores *k* subgroup means per conserved field in an element spanning *s* fine cells. On a mesh of *N* native cells the assembled system advances **3 × (N/s) × k** unknowns. The shallow decoder uses one shared network to blend a limited linear profile and a translated sigmoid. With multiple means, it shifts and limits the shared profile within each subgroup to recover the evolved means. Increasing the hidden-layer width changes the cost of evaluating this profile. Increasing *k* also changes the state advanced by the solver and the number of fluxes evaluated at each time step.

The search covered 14 combinations of element support (2, 4, 8, 16 or 32 fine cells) and latent dimension (1, 2, 4 or 8 per field), retaining at least two fine cells per latent mean. Each geometry was tested with the previous four-unit rational design and 16 Latin-hypercube combinations drawn from the following settings.

| Setting | Values |
|---|---|
| Hidden width | 2, 4, 8, 12, 16 |
| Hidden activation | tanh, SiLU, rational |
| Sigmoid steepness | 3, 5, 8, 10, 14, 20, 32 |
| L2 weight penalty | 10⁻⁶, 10⁻⁵, 10⁻⁴, 10⁻³ |
| Local training tubes | 16 or 64, balanced across four wave families |
| Sensor threshold and output-logit shift in finalist calibration | 0.004, 0.02, 0.08 crossed with −2, 0, +2 |

Each training tube contributed 17 snapshots. Initial fits used up to 6,000 weighted active reconstruction rows. Eight independently generated local tubes screened the candidates. For each geometry the top three candidates and the default were refitted on all active rows of their respective training corpora. Only converged fits entered final selection. Sixteen fresh local tubes selected the network and gate calibration, followed by 32 untouched tubes for evaluation. Each set included general Riemann data, moving contacts, isolated shocks and a broader two-state distribution. Local scores average the three field errors at four nonzero times against exact Riemann solutions. Each field is scaled by its mean absolute exact value, with a 5%-of-sound-speed floor for velocity. The selection and test sets each use two reference CFLs (0.45 and 0.8).

The global study evaluates the frozen network for each geometry on the standard Sod problem. All methods produce 41 outputs on the common 4,096-cell mesh to time 0.2. Error is the mean of the final relative spatial L1 errors in density, velocity and pressure. Speedup includes decoding and checks and uses a common, warmed 4,096-cell DG(0) reference with 2,160 steps. Seven randomly interleaved online runs provide each median. Offline training time is recorded separately. The comparison also remeasures full DG, previous AE configurations, the previous mean-error POD front, default decoders on the expanded grid, and controls with the selected sigmoid/contact treatment and the neural blend disabled. The global Pareto envelope measures performance on this particular Sod tube.

![Measured cost–accuracy fronts and the influence of latent dimension at fixed 16-cell support](results/ae-tuning-pareto.png)

### What improved on the global tube

The fastest configuration under **0.30% mean error** used a 2,048-cell native mesh, four cells per element, one mean per field, and 400 steps. It advances 1,536 unknowns and returns all 41 outputs on the 4,096-cell mesh. Its 16-unit SiLU gate was trained on 64 tubes with sigmoid steepness 10, L2 penalty 0.001, sensor threshold 0.08 and zero output-logit shift. The same-run fine DG baseline took 175.13 ms.

| At the 0.30% target | Mean error vs. exact | Median time | Speedup vs. fine DG |
|---|---:|---:|---:|
| Full DG, fastest qualifying setting | 0.2978% | 17.54 ms | 9.98× |
| Previous POD DD-FEM | 0.2996% | 16.50 ms | 10.62× |
| Previous autoencoder DD-FEM | 0.2916% | 10.31 ms | 16.98× |
| Default rational gate on the expanded grid | 0.2814% | 9.20 ms | 19.03× |
| Locally tuned SiLU gate | **0.2796%** | **8.90 ms** | **19.68×** |

Most of the 13.7% runtime reduction from the previous AE comes from the new mesh and time-step combination. Switching from the default to the tuned gate at that same point saves a further 0.30 ms. Disabling the neural blend gives 0.3438% error in 8.37 ms and misses the target. The tuned density, velocity and pressure errors were 0.2553%, 0.4079% and 0.1755%. At a looser 0.50% mean error limit the tuned AE reaches 29.50×, versus 24.88× for the previous AE. At a 1% limit the fastest gate-off control reaches 42.85×, ahead of the tuned AE at 40.97×.

### What latent dimension changes

The following comparison fixes the native mesh at 4,096 cells, the support at 16 cells and the time integrator at 1,440 steps. The default column holds the gate hyperparameters fixed and retrains the weights at each dimension. The tuned column uses the independently selected gate for each dimension. The single-mean and multi-mean solvers use different kernels, so the runtime increase includes the implementation cost of reconstructing and limiting subgroup faces.

| Means per field per element | Global unknowns | Tuned local test error | Tuned global Sod error | Default global Sod error | Tuned median time |
|---:|---:|---:|---:|---:|---:|
| 1 | 768 | 2.595% | 0.4883% | 0.4479% | 25.61 ms |
| 2 | 1,536 | 1.800% | 0.3165% | 0.2990% | 151.48 ms |
| 4 | 3,072 | 1.164% | 0.3107% | 0.2255% | 296.55 ms |
| 8 | 6,144 | 0.781% | 0.3418% | 0.1504% | 576.10 ms |

More latent means improved the local Riemann test error throughout the sweep at this support. The default decoder also improved monotonically on global Sod. For eight means, local calibration reduced the held-out error from 0.874% to 0.781% but raised global Sod error from 0.1504% to 0.3418%. At fixed global dimension the smaller elements also performed better here. Using 3,072 unknowns and 1,440 steps, the tuned (support, means per field) combinations (4, 1), (8, 2), (16, 4) and (32, 8) gave 0.1177%, 0.1426%, 0.3107% and 0.3607% Sod error, respectively.

For the four-cell, single-mean decoder used at the 0.30% target, the mean local test error fell from 0.683% to 0.661% (paired bootstrap 95% interval of −0.031 to −0.012 percentage points, resampling 32 tubes). Transfer to two other global jumps was mixed. The tuned operating point reduced left-running shock error from 0.0832% to 0.0534% versus the previous AE, while moving-contact density error rose from 0.0518% to 0.0727%.

To reproduce the search, benchmark and figure from this directory, run the following commands.

```bash
python tune_autoencoder.py
python benchmark_tuned_autoencoder.py
python plot_tuned_autoencoder.py
```

`tune_autoencoder.py --resume` reuses completed geometry checkpoints from the same experiment. The comparison also reads the earlier element-size study and its released weights. Saved results include [search settings, optimizer diagnostics and local scores](results/ae-tuning-selection.json), [selected and default weights](results/ae-tuning-weights.npz), and [all global timings, per-field errors, rejected cases and paired holdout results](results/ae-tuning-pareto.json). Use `tune_autoencoder.load_tuned_model(cells, size, latent)` to instantiate a released local model.

## Enlarging the learned elements

![Accuracy and runtime as the number of fine cells in one trained element increases](results/element-size-study.png)

Here the element size is the number of adjacent fine cells represented by one trained local profile. On the fixed 4,096-cell unit tube, elements spanning 16, 32 and 64 fine cells give 256, 128 and 64 assembled elements. The experiment retains the same 512-cell local training tubes. It retrains the POD modes and shallow rational gates on the enlarged sections of those tubes.

The fixed-local-dimension comparison uses two POD coefficients per field (a mean and one learned mode) or one encoded mean per field for the autoencoder. The fixed-global-dimension comparison increases the POD rank from 2 to 4 to 8, and the number of autoencoder means per element from 1 to 2 to 4. This keeps POD at 1,536 unknowns and the autoencoder at 768. The multi-mean gate is trained on the fluctuation remaining after removing each subgroup mean. One network predicts a shape across the whole element, then each subgroup receives a conservative shift to reproduce its own evolved mean. This changes the support of the learned model.

At 720 fixed steps with 64 training tubes, decreasing the number of assembled interfaces reduces runtime. Accuracy deteriorates for both methods as the element grows from 8 to 64 cells.

| Fine cells per element | Number of elements | POD runtime | POD mean error | Autoencoder runtime | Autoencoder mean error |
|---:|---:|---:|---:|---:|---:|
| 4 | 1,024 | 44.81 ms | 0.201% | 21.06 ms | 0.273% |
| 8 | 512 | 24.14 ms | 0.265% | 13.42 ms | 0.249% |
| 16 | 256 | 14.62 ms | 0.531% | 10.10 ms | 0.489% |
| 32 | 128 | 9.79 ms | 1.104% | 7.45 ms | 0.999% |
| 64 | 64 | 7.24 ms | 2.358% | 6.08 ms | 2.275% |

At a fixed global unknown count, the 16-, 32- and 64-cell autoencoders gave 0.489%, 0.633% and 1.277% mean error. Their median runtimes were 10.10, 41.90 and 39.11 ms. Coarse-element enrichment recovers some of the accuracy lost by retaining a single mean. The 16-cell layout still performs best of these three matched configurations. For POD, the corresponding rank-2, rank-4 and rank-8 errors were 0.531%, 1.336% and 4.586%, with runtimes of 14.62, 147.16 and 143.07 ms. The higher-rank and multi-mean variants use different assembly kernels, so these are implementation-specific timings.

### Physical interface traces

The revised POD solver extends the trained spatial modes continuously to the element boundaries and assembles the weak equations using their continuous mass matrix. For one monotone learned fluctuation, changing variables from position to the modal coordinate gives a two-point Gauss volume rule. Higher ranks use quadrature over several segments in modal coordinates. The shallow autoencoder evaluates its limited slope and translated sigmoid at the physical faces and preserves their bin averages for output. A MUSCL–Hancock predictor advances the face states by half a step before the common interface flux is computed. Each interior flux cancels between neighboring balances. [Solver implementations](continuous_elements.py).

![Remeasured full DG and previous and revised local model Pareto fronts for the Sod shock tube](results/element-size-pareto.png)

The extended sweep retimes the earlier configurations alongside the revised models. It includes full DG(0) and DG(1) with compiled time-step loops, plus a diagnostic that switches off the learned acoustic-front blend while retaining the contact reconstruction and Hancock update. Every configuration returns 41 snapshots on the same grid. Reported online times are medians over seven interleaved single-thread runs, excluding offline fitting. The primary error gives equal weight to the final relative L1 errors in density, velocity and pressure against the exact solution. [All configurations, control runs and transfer checks](results/element-size-pareto.json) · [Large-element training diagnostics](results/large-element-training.json).

Of 1,471 tested configurations, 1,410 passed the checks. Each entry below is the fastest measured speedup meeting the indicated mean-error ceiling. The common reference took 177.8 ms.

| Mean-error ceiling | Full DG | Previous POD | Revised POD | Previous autoencoder | Revised autoencoder | Gate off |
|---|---:|---:|---:|---:|---:|---:|
| 0.30% | 10.02× | — | 10.63× | — | 16.71× | 9.04× |
| 0.50% | 13.76× | 3.60× | 13.20× | 12.45× | 24.54× | 25.47× |
| 1.00% | 25.40× | 20.67× | 28.86× | 26.89× | 36.48× | 42.42× |
| 2.00% | 34.05× | 33.39× | 40.45× | 35.26× | 44.29× | 45.96× |

At the 0.30% ceiling, eight-cell elements gave the fastest qualifying POD and autoencoder solves. The autoencoder used 1,536 unknowns and 520 steps, reaching 0.292% in 10.64 ms. The gate-off control was competitive at looser targets. The smallest measured mean errors across the entire sweep were 0.071% for full DG, 0.138% for POD and 0.137% for the autoencoder. On the separate left-running shock, the two revised 0.30%-target settings gave final density errors of 0.106% for POD and 0.071% for the autoencoder. On the moving contact their density errors were 0.231% and 0.052%.

```sh
python train_large_elements.py  # optional: regenerate the supplied larger-element weights
python compare_element_sizes.py
python plot_element_sizes.py
```

## Speed versus accuracy across solver settings

![Method-specific Pareto fronts comparing mean relative error and online speedup](results/pareto-sod.png)

Each marker is one measured solver setting. A setting belongs to its method's front when no other tested setting of that method is at least as fast and as accurate, with a strict improvement in either quantity. The horizontal axis measures speedup against one fixed compiled reference, a 4,096-cell DG(0) solve with 2,160 steps and contact-corrected Rusanov flux. For each primitive field the vertical error is the sum of absolute differences from the exact Sod solution at t = 0.2 divided by the sum of absolute exact values. The main figure gives density, velocity and pressure equal weight. The field panels recompute the fronts separately for each error. [Field-by-field plots](results/pareto-fields.png) · [Vector figures](results/pareto-sod.pdf).

The sweep evaluated 1,111 configurations. Of these, 107 full DG, 444 POD and 513 autoencoder settings completed the rollout and passed the checks. Five DG settings and 42 autoencoder settings encountered an inadmissible state. The mean-error plot contains 43 full DG, 43 POD and 48 autoencoder points. The table gives the maximum measured speedup satisfying each error target. The reference took 184.8 ms.

| Maximum mean error | Full DG | POD DD-FEM | Autoencoder DD-FEM |
|---|---:|---:|---:|
| 0.30% | 10.02× | — | — |
| 0.50% | 13.74× | 3.74× | 13.27× |
| 1.00% | 25.24× | 21.26× | 28.38× |
| 2.00% | 33.29× | 34.38× | 36.14× |

The smallest measured mean errors were 0.071% for DG(1), 0.439% for POD and 0.362% for the autoencoder. At the 0.50% target the fastest qualifying DG(1) and autoencoder runs took 13.45 and 13.92 ms, with overlapping interquartile timing ranges. At 1.00%, the best autoencoder used 768 unknowns, 120 steps, 16 training tubes and a four-unit rational gate. It took 6.51 ms to reach 0.897%. At those same settings, tanh gave 0.909% at 25.52× and SiLU gave 0.918% at 26.43×. The rational activation was $z(27+z^2)/(27+9z^2)$.

| Method | Settings varied |
|---|---|
| Full DG | 32 through 4,096 cells for piecewise-constant DG(0), 32 through 2,048 for slope-limited DG(1), original or contact-corrected Rusanov flux, and multiple time steps for each mesh |
| POD DD-FEM | 256 through 4,096 underlying cells, blocks of 4, 8 or 16 cells, 2–4 modes per conserved field including the constant, local data, and time steps. The two-mode element samples one or three interior faces. Higher ranks use full interior quadrature. |
| Autoencoder DD-FEM | The same underlying meshes and block sizes, 8, 16 or 32 latent averages per field per 128 cells, one hidden layer of width 4 or 8, tanh, SiLU or a pole-free rational activation, local data, and time steps |

Every solve starts from the same diaphragm position and returns 41 conserved-field snapshots at the same times and 4,096 fine-cell centers. DG(1) evaluates its linear polynomial there, while piecewise-constant fields retain their native values within each cell. The comparison times encoding, SSP-RK2 integration, reconstruction, physical-state checks and balance diagnostics. A complete untimed rollout warms each configuration. Seven single-thread timing passes interleave the candidates in seeded random order. Error evaluation, file I/O, JIT compilation and offline fitting are outside the timer. The individual timings let readers inspect close calls.

For the crossed architecture study, the 16 original tubes and the targeted set of 64 tubes supply 17 times per tube. Each snapshot contributes its two central sections. The targeted set includes the original tubes plus 16 moving contacts, 16 isolated shocks and 16 broader Riemann problems. All 36 shallow gates reached the optimizer's projected-gradient tolerance. The sweep also includes the earlier 129-time checkpoints trained on 16 original, 64 random and 64 targeted tubes. Training uses local tubes only. Front membership is determined on this particular global Sod problem. [Training diagnostics](results/pareto-training.json).

The [frontier table](results/pareto-fronts.csv) identifies the unknown count, step count, flux, basis or gate settings for every plotted point. The [complete sweep](results/pareto-sod.json) includes all configurations, failed rollouts, runtimes, field errors and reference ID. From the configured example environment, run

```sh
python pareto_training.py  # optional: refit the supplied local weights
python pareto_sod.py
python plot_pareto.py
```

## Revised POD and nonlinear elements

Of the two selected DD-FEM models, the revised POD element gives the fastest solve on the 4,096-cell Sod problem. The shallow gated autoencoder gives the smallest density error and resolves the shock in 8.3 fine cells. The animation follows both discontinuities in coordinates centered on their exact positions. [View the final frame](results/element-comparison.png).

![Moving density profiles for the original and revised elements alongside online timings and final errors](results/element-comparison.gif)

| Method | Online median | Density error | Velocity error | Pressure error | Shock width in cells |
|---|---:|---:|---:|---:|---:|
| Full DG, Rusanov | 145.3 ms | 0.470% | 0.593% | 0.285% | 7.7 |
| Full DG, contact-corrected flux | 158.8 ms | 0.400% | 0.593% | 0.285% | 7.7 |
| Previous POD | 88.8 ms | 0.603% | 1.117% | 0.447% | 14.8 |
| Revised POD, 16 tubes | **36.7 ms** | 0.451% | 0.732% | 0.341% | 11.1 |
| Previous gated autoencoder | 250.3 ms | 0.547% | 0.735% | 0.369% | 9.0 |
| Revised gated autoencoder, 64 tubes | **50.4 ms** | **0.268%** | 0.606% | 0.291% | 8.3 |

Errors are relative spatial L1 errors against the analytic solution at t = 0.2. Shock width is the distance between 90% and 10% of the density jump. The median covers five single-threaded, warmed runs on Apple silicon, with randomized run order and the same 41 full-field outputs. All reduced rows use 720 steps and both compiled full solvers use 2,160. Against full DG with the same contact-corrected flux, the speedups are **4.33× for POD** and **3.15× for the autoencoder**. At the full solver's time step they are 1.57× and 1.10×. Timings exclude training, JIT compilation, plotting and file I/O.

Both revised models evolve 3,072 coefficients, up from 960 previously and a quarter of the 12,288 full-order unknowns. Shorter elements, limited reconstruction and compiled flux evaluation contribute to the change in accuracy and runtime. Mean excess density variation near the shock, normalized by the density jump, fell from 1.332 to 0.048 for POD and from 0.00785 to 0.00081 for the autoencoder. The POD shock midpoint moved from 0.57 to 1.64 fine cells ahead of exact even as its profile narrowed. Both revised solutions maintained positive density and pressure, with maximum conservation residuals below 7 × 10⁻¹⁶ at the saved Sod times. [All timings, shock diagnostics and original-flux controls](results/element-comparison.json).

### Coarse full DG at the same number of unknowns

With three conserved variables per cell, 1,024 piecewise-constant DG cells give exactly the 3,072 unknowns advanced by each DD-FEM. All three methods use 720 SSP-RK2 steps of size 1/3,600. The fine reference uses 4,096 cells and 2,160 steps. All four methods use the same contact-corrected numerical flux.

| Method | Online median | Speedup vs. fine DG | Density error | Velocity error | Pressure error | Shock width in fine cells |
|---|---:|---:|---:|---:|---:|---:|
| Fine DG | 164.5 ms | 1.00× | 0.400% | 0.593% | 0.285% | 7.7 |
| Coarse DG | **17.9 ms** | **9.20×** | 1.042% | 1.875% | 0.866% | 30.7 |
| POD DD-FEM | 36.3 ms | 4.53× | 0.451% | 0.732% | 0.341% | 11.1 |
| Gated autoencoder DD-FEM | 48.8 ms | 3.37× | 0.268% | 0.606% | 0.291% | 8.3 |

The error columns use relative spatial L1 against the analytic solution at t = 0.2 at the same 4,096 fine-cell centers. Each coarse cell returns its constant DG value at its four fine centers. Shock width uses 90% and 10% crossings interpolated between native density samples and is reported in units of the fine spacing. Timings are medians of nine interleaved, warmed, single-thread runs including 41 outputs on the common grid. Returning the coarse fields on their native mesh takes 17.2 ms.

Coarse DG is 2.03× faster than POD and 2.73× faster than the autoencoder. POD reduces density error by 57% relative to coarse DG and the autoencoder reduces it by 74%. If the numerical fine-DG solution is the reference, the final density, velocity and pressure errors are 0.645%, 1.286% and 0.582% for coarse DG, 0.054%, 0.142% and 0.057% for POD, and 0.156%, 0.034% and 0.014% for the autoencoder.

Run `python compare_coarse_dg.py` in this directory to reproduce the comparison. The results also include the original Rusanov flux on both DG meshes. [Timings and both error references](results/coarse-dg-comparison.json).

### How the local elements are assembled

- **Linear POD.** Each eight-cell block carries a mean and one learned spatial coefficient per conserved field. The spatial mode comes from the leading reflection-odd POD mode after equalizing the energy of the three fields. Limiting its coefficient at both Runge–Kutta stages keeps the reconstruction in the same linear space. Three sampled interior fluxes approximate the modal weak equation. One flux at each shared boundary gives equal and opposite contributions to the neighboring mean equations.
- **Nonlinear manifold.** The encoder stores the three conserved means of each four-cell block. A shared 49-parameter gate with one eight-unit tanh layer blends a limited slope with a translated sigmoid profile. In smooth stencils the solver skips the neural evaluation. Near a material contact it steepens the density profile and reconstructs the associated momentum and energy changes at the local velocity and pressure. The online residual decodes just the two endpoint cells of each block. A full reconstruction is needed only at output times.
- **Contact transport.** Both models reduce Rusanov dissipation on the material wave when pressure and velocity nearly agree across an interface. The flux becomes exact upwinding on an isolated contact and recovers the original Rusanov flux at acoustic jumps. With the original flux and contact treatment switched off, the revised elements give Sod density errors of 0.516% for POD and 0.472% for the autoencoder. [Local elements and time integrator](sod_elements.py).

### Did enriching the local data help?

Each 512-cell training tube contributes its two central 128-cell sections at 129 times. The 64-tube sets each supply 16,512 section snapshots, four times the original count. The random extension adds 48 draws from the original distribution. The targeted extension adds 16 moving contacts, 16 isolated compressive shocks and 16 broader Riemann problems, including waves moving in both directions.

Selection used 16 independently seeded local rollouts, four per family. The score averages relative space-time L1 errors in density, velocity and pressure against fine DG on the central sections, with a sound-speed floor on the velocity denominator. A 16-tube model is retained when its score is within 1% of the best. The global Sod trajectory was reserved for evaluation.

| Local training set | POD validation error | Autoencoder validation error | Autoencoder Sod density error |
|---|---:|---:|---:|
| Original 16 | **0.8012%** | 0.2802% | **0.2645%** |
| Random 64 | 0.8016% | 0.2766% | 0.2662% |
| Targeted 64 | 0.8047% | **0.2721%** | 0.2680% |

The targeted data lowered the autoencoder's validation error by 2.9% relative to 16 tubes. The 16-tube decoder was slightly more accurate on Sod alone. All three gate fits reached the optimizer's projected-gradient tolerance. The selected 64-tube fit took 474 iterations and 32.8 s for feature collection and fitting. [Training seeds and optimizer diagnostics](results/element-training.json) · [Trained weights and modes](results/sod-elements.npz).

Two further global tests compare with exact translating jumps. On a left-running shock, the final density error fell from 0.208% to 0.088% for POD and from 0.075% to 0.055% for the autoencoder. On a moving contact, it fell from 0.933% to 0.502% and from 0.092% to 0.030%, respectively. The revised autoencoder transported this contact with relative velocity and pressure errors below 10⁻¹⁴. These two global tests use 920 and 880 reduced steps to accommodate their wave speeds. [Transfer cases and field-by-field errors](results/element-comparison.json).

From the environment described under [Reproduce](#reproduce), run the following in this directory. Add `--train` to the first command to regenerate all three training sets and refit the models. In Python, `improve_sod.load_selected_models(cells)` returns the selected POD and nonlinear elements for any positive multiple of eight fine cells.

```sh
python improve_sod.py
python visualize_elements.py
python -m pytest -q ../../tests/test_sod_elements.py
```

## From a short training tube to the global solve

![Animation of the retained local training sections, POD reconstruction, larger Sod tube and shared interface flux](results/local-to-global.gif)

In the upper panels, the darker of the two green sections supplies the density profile on the right. The dashed curve is its projection onto the trained basis. When the local run finishes, the lower plots advance the separate global Sod problem. The green ruler spans four of its 32 sections, the length of one training tube at the same cell spacing. The right panel enlarges the boundary between sections 23 and 24. The signed readouts give the contribution of that one face to each section’s mass balance.

[View the frame at shock crossing](results/local-to-global.png) · [Inspect all 16 training runs on a common density scale](results/training-cases.png) · [See the local modes and sampled faces](results/local-training.png)

1. **Generate local data.** Run 16 independent 512-cell tubes, each four sections long. Vary density, velocity, pressure and diaphragm position. Reverse the high-pressure side in half of the runs. Save the two central sections every four steps, including the initial condition. This yields 4,128 snapshots of 128 cells each. All global Sod fields are reserved for evaluation.
2. **Train one local element.** Remove each section mean and pool the three conserved fields with equal aggregate energy. Retain a constant mode and nine spatial POD modes. Each field has its own ten coefficients. Separately fit 12 POD modes to the interior face fluxes after subtracting a linear interpolation between the two end fluxes.
3. **Assemble the sections.** Place 32 copies of the local element along the unit tube. At each shared face, compute one Rusanov flux from the adjacent reconstructed traces. It enters the two section balances with opposite signs. The constant mode lets the reduced weak equations enforce a balance for each conserved variable in every section.
4. **Advance the reduced system.** At each Runge–Kutta stage, evaluate 17 of 127 interior faces per section. Pivoted QR chooses 12 faces and five more improve the least-squares reconstruction. Apply the precomputed flux-to-mode map, update the 960 coefficients, and reconstruct the fields at 41 common output times. The full calculation advances 12,288 cell values. Both solvers start from the same piecewise-constant state, with the diaphragm on a section boundary.

### Which initial states were used for local training?

Each training run draws the two gas states independently within the ranges below. The diaphragm starts on a randomly selected cell face in the middle half of the 512-cell tube. Odd-numbered runs put the higher-pressure state on the left and even-numbered runs put it on the right. Run 01, shown in the animation, starts with the diaphragm after cell 174.

| Training state | Density range | Velocity range | Pressure range |
|---|---:|---:|---:|
| Higher-pressure gas | 0.78–1.25 | −0.16–0.18 | 0.70–1.35 |
| Lower-pressure gas | 0.11–0.32 | −0.14–0.17 | 0.09–0.30 |

## Accuracy and timing

Final errors below are relative spatial L1 errors against the analytic solution sampled at the 4,096 cell centers. The two reduced rows use the same trained bases and face samples.

| Method | Steps | Online median | Speedup | Density error | Velocity error | Pressure error |
|---|---:|---:|---:|---:|---:|---:|
| Full DG | 2,160 | 0.360 s | 1.00× | 0.470% | 0.593% | 0.285% |
| Hyper-reduced DD-FEM | 2,160 | 0.272 s | 1.32× | 0.599% | 1.099% | 0.442% |
| Hyper-reduced DD-FEM, 3× time step | 720 | 0.094 s | 3.81× | 0.603% | 1.117% | 0.447% |

Relative to **full DG** at the final time, the 720-step errors are 0.150% in density, 0.538% in velocity and 0.167% in pressure. The shock is the sharper of the two right-going features. The table locates each front by a linearly interpolated midpoint of its density jump.

| Front at t = 0.2 | Exact | Full DG | DD-FEM, 720 steps |
|---|---:|---:|---:|
| Contact | 0.685491 | 0.684529 | 0.684096 |
| Shock | 0.850431 | 0.850659 | 0.850571 |

The reduced shock-position error is 0.57 fine cells. The contact is spread over several cells by numerical diffusion and its midpoint is 5.71 cells left of the exact position. The analytic rarefaction occupies x = 0.26336 to 0.48595. Within that interval the reduced density error is 0.769%. The reduced solution also shows oscillations near discontinuities. Over the 41 outputs its minimum pressure is 0.0716, compared with the initial minimum of 0.1. The time-step comparison applies to this tube and these trained modes.

For each conserved quantity we subtract the time-integrated net boundary flux from the change in its domain integral. All three maximum absolute residuals were below 5 × 10⁻¹⁵ at saved times for the 720-step run. The pressure difference at the ends provides a net momentum input.

Timings are the median of five runs after warm-up on macOS arm64 with single-threaded BLAS. They include the time integration, reconstruction and checks at the same 41 output times. Offline training and preparation of the reduced operators took 0.379 s. File I/O and drawing are outside the timed runs. The [benchmark JSON](results/benchmark.json) includes every timing, field error, positivity diagnostic and face index.

## Nonlinear manifold at the shock

A local autoencoder with a conservative averaging encoder and a learned front profile reduces ringing while keeping the same 30 coordinates per section. At 720 steps its final shock was 9.0 fine cells wide, compared with 14.8 for hyper-reduced POD and 7.7 for full DG. [See the moving-front comparison and fixed-decoder controls](AUTOENCODER.md).

The [one-hidden-layer masked decoder](AUTOENCODER.md#shallow-masked-decoder) uses a sparse output layer to evaluate just the hidden units needed at flux faces.

## Reproduce

From this directory, with Python 3.11 or later, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python benchmark.py
python visualize.py --original
python training_workflow.py
```

The benchmark writes the trajectories to `runs/fields.npz` and the measurements to `results/benchmark.json`. The renderers write the animations and figures to `results/`. The local-to-global renderer replays the local training runs with the benchmark seed and reads the stored basis and global fields. The [solver](shock_tube.py) contains the exact solution, full solver, training procedure and reduced assembly. To run the [focused tests](../../tests/test_shock_tube.py), install pytest and run `python -m pytest -q ../../tests/test_shock_tube.py` from this directory.
