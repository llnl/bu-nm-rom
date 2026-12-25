# Four interacting shocks with local DD-FEM

![Synchronized density fields for full DG, coarse DG and two-rate POD/DG above a density cross-section and the error history for each competitor](results/two-rate-dg-comparison.gif)

**Full DG, coarse DG and two-rate POD/DG on the same shock.** The three panels follow `shock_638060`, a rotated four-quadrant interaction from the eight-shock study, at 25 matching times from 0 to 0.25. From left to right they show the 512² full DG reference (1,152 steps), 384² coarse DG (576 steps) and 456² two-rate POD/DG (576 fine steps, 8% refinement threshold). All three use the same density scale. The dashed line marks the cut plotted below. The error plot averages the relative spatial L¹ errors in density, both velocities and pressure on the 512² reference grid.

On this shock, two-rate POD/DG finished with **0.618% error in 1.164 s**, compared with **0.814% in 2.224 s** for coarse DG. This is a **1.91× speedup on the animated shock**, using the median of five paired timings. Across all eight shocks, the speedup was **2.12×**. Run `python animate_two_rate.py` from this directory to reproduce the animation. [Eight-shock fine-mesh comparison](#lowering-the-worst-final-error-across-eight-shocks)

The unrotated baseline uses the four constant gas states below, which meet at the center of the unit square. Each initial interface produces a shock. The curved fronts and their intersection test how well a reduced element trained on small patches transfers to a larger mesh. We use Configuration 3, ideal-gas Euler with γ = 1.4, transmissive boundaries, and a final time of 0.25. [Kurganov and Tadmor, Configuration 3](https://doi.org/10.1002/num.10025)

| Quadrant | Density | x velocity | y velocity | Pressure |
|---|---:|---:|---:|---:|
| Northeast | 1.5 | 0 | 0 | 1.5 |
| Northwest | 0.5323 | 1.206 | 0 | 0.3 |
| Southwest | 0.138 | 1.206 | 1.206 | 0.029 |
| Southeast | 0.5323 | 0 | 1.206 | 0.3 |

## Two-rate POD/DG DD-FEM against coarse DG

This hybrid DD-FEM uses a trained linear POD reconstruction on smooth patches and full DG(0) cell states on shock patches to solve the **nonlinear two-dimensional Euler equations**. The density sensor reclassifies each 6×6 patch every six fine steps using neighboring mean jumps and within-patch density variation. The original sweep used refinement and coarsening thresholds of 20% and 10% of the patch mean density. The opening animation uses 8% and 4%.

![Local donor density and modes, patch assembly with a shared flux, matched global fields and error](results/two-rate-pod-workflow.png)

On a smooth patch, four 3×3 subcell averages per conserved field determine the constant plus three spatial modes. Shock patches retain all 36 cell values per field. The 174² example above assembles 29×29 patches. The outlined donor and assembled smooth patch show where the trained map applies. The marked interface uses one Rusanov flux with opposite signs on its two neighbors. Faces touching a DG patch use fresh fluxes every fine step. Smooth-only faces use midpoint quadrature on the three-cell spans and reuse the resulting residual for two steps. The state receives its update on every fine step.

The modes come from 65,536 mean-free patch fluctuations drawn from 512² DG simulations of local waves and rotated interactions. Each training field contributed normalized fluctuations from density, the two momenta and total energy. The donor pictured is a 24×24 window from a trajectory with transmissive exterior boundaries. Its 6×6 crop inherits the surrounding DG solution. The packaged three-mode projector can be recovered from the included empirical Gram matrix. [POD modes](results/two-rate-pod-modes.npy) · [Training covariance and donor window](results/two-rate-pod-training.npz)

![Measured settings and nondominated fronts for two-rate POD/DG and coarse DG](results/two-rate-pod-pareto.png)

Each point uses one setting on all eight shocks. The left panel shows the broad sweep after tuning. The right panel zooms in on the nine settings in the five-block fine-mesh study. Its most accurate points are 384² DG (0.814% worst error) and 456² POD/DG (0.618%). Each panel uses its own paired timings and shows speedup against the same archived 512² DG reference. Faint markers show tested settings and lines connect nondominated points within each family. [Fine-mesh measurements](results/two-rate-worst-error.json)

The table below gives the fastest eligible shared setting under each error ceiling in the original sweep.

| Worst-error ceiling | Two-rate POD/DG mesh / steps | Worst error | Speedup over 512² DG | Coarse DG mesh / steps | Worst error | Speedup over 512² DG | Coarse time / POD time |
|---|---|---:|---:|---|---:|---:|---:|
| 3% | 222² / 288 | 2.978% | 136.4× | 216² / 288 | 2.885% | 72.7× | 1.88× |
| 4% | 174² / 192 | 3.903% | 234.8× | 172² / 192 | 3.793% | 155.4× | 1.51× |
| 5% | 144² / 192 | 4.913% | 287.7× | 138² / 144 | 4.949% | 239.5× | 1.20× |

The original sweep through 264² contained 23 qualifying POD/DG settings and 35 coarse-DG settings. Of the 26 coarse-front points, **23 have a POD/DG setting with both lower error and shorter runtime**. In that sweep the 252², 258² and 264² coarse meshes with 288 steps retained the accurate end of the front. The lowest worst-case errors were 2.011% for coarse DG and 2.274% for POD/DG. The finer-mesh comparison below retests those three endpoints. [Settings, field errors, every-step checks, gate results and raw timings](results/two-rate-pod-dg.json)

For each shock, error is the mean of the four final relative spatial L¹ errors in density, both velocities and pressure. Conserved fields are conservatively remapped to the 512² reference grid before conversion to primitive variables. Qualification requires at most 5% worst error, positive density and pressure, boundary-corrected conservation defect at most 10⁻¹⁰ and strictly below 2% excess central density-line total variation at initialization and every fine step on the 128² diagnostic grid. Plot markers show all qualifying settings and lines connect each family’s nondominated points.

The archived timings use warmed CPU kernels on macOS arm64 with one BLAS thread. Speedup divides the sum of eight reference solve times by the sum of eight case medians. Each reference used 512² DG(0) with 1,152 SSPRK2 steps. The two competitors used forward Euler to the same final time of 0.25. Timed solves include initialization and 25 complete fields on the same 512² output grid. Basis fitting and every-step certification run separately. Front points have three measurements per shock. Some dominated settings have one, and each reference was timed once.

From this directory, run the following commands with the example dependencies installed. The first prints the archived comparison. Verification builds and caches the eight reference trajectories on first use. Timings are written as JSON lines. Use the same hardware and thread count when reproducing both sides.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python two_rate_study.py summary
python two_rate_study.py verify
python two_rate_study.py time --repeats 3 > two-rate-timings.jsonl
python two_rate_study.py time-reference --repeats 1 > reference-timings.jsonl
python plot_two_rate_pod.py
python -m pytest -q ../../tests/test_two_rate_pod.py
```

### Finer meshes at the three accurate DG endpoints

The second sweep held the 6×6 patch, learned basis, shock sensor, quadrature and two-rate update fixed. It tried eight meshes from 270² through 312² in increments of six cells per side. Each mesh ran with 192, 288, 384 and 576 fine steps to the same final time. The eight evaluation shocks also informed this tuning.

All eight meshes encountered an inadmissible run with 192 or 288 steps. The 384- and 576-step runs completed on every shock. Thirteen of these settings achieved lower worst-case error than 252² DG and advanced to the every-step checks. All thirteen passed. On every mesh, 384 steps gave lower final worst-case error than 576 steps. For the 384-step runs we regenerated density-line variations at all 1,153 reference time levels and checked each candidate against the coincident reference state.

![Worst final error and matched runtime for the finer POD/DG settings and three DG controls](results/two-rate-fine-mesh.png)

**One setting beat all three DG endpoints on each of the eight shocks.** Two-rate POD/DG on 294² cells with 384 fine steps reached 1.944% worst-case error, peaked at 0.852% ringing and averaged 498.5 ms. The table compares that same setting with each DG mesh, all run for 288 steps.

| Coarse DG mesh | DG worst error | DG runtime | DG time / POD time | Range across five timing blocks |
|---|---:|---:|---:|---:|
| 252² | 2.212% | 631.0 ms | 1.27× | 1.21–1.31× |
| 258² | 2.108% | 716.8 ms | 1.44× | 1.42–1.50× |
| 264² | 2.011% | 757.5 ms | 1.52× | 1.48–1.53× |

Selecting the fastest POD/DG mesh for each endpoint gave 276² for 252² DG (459.9 ms, 2.191% worst error, 1.37× faster), 288² for 258² DG (478.8 ms, 2.046%, 1.50×) and 294² for 264² DG (498.5 ms, 1.944%, 1.52×). Each used 384 steps and won all 40 paired timings against its respective DG control. The 312² mesh with 384 steps gave the lowest worst-case error in this sweep, 1.781%, at 546.3 ms.

Taken together, the original sweep and these head-to-head timings cover all 26 points on the original **eight-shock aggregate** coarse-DG front. The 172² DG mesh with 192 steps on `shock_638060` remained uncovered in that campaign. The focused sweep below revisits it.

The comparison times initialization, advancement and 25 complete fields on the 512² output grid. Each of five serial timing blocks randomized shock order and then solver order within each shock. The reported runtime is the mean of the eight per-shock medians. Each setting uses the same mesh and step count across the shocks. [Screening outcomes, per-step extrema, per-shock errors and all timing samples](results/two-rate-fine-mesh.json)

To regenerate the focused figure from the packaged data, run `python report_fine_mesh.py`. To repeat the experiment with the thread settings above, run the following commands.

```sh
python fine_mesh_study.py screen
python fine_mesh_study.py audit
python fine_mesh_study.py time --repeats 5
python report_fine_mesh.py --from-runs
```

### Eight-shock Pareto gate

On `shock_638060`, **192² two-rate POD/DG with 216 fine steps** reduced the mean of the four final relative L¹ errors from **3.7935% to 3.5842%** against the 512² reference. It used the same rank-four 6×6 smooth-patch POD reconstruction, learned basis, shock sensor, DG flux and two-rate schedule as the original study. Only the mesh and fine-step count changed.

| Method | Mesh / fine steps | Final error | Maximum ringing | Median runtime |
|---|---|---:|---:|---:|
| Coarse DG | 172² / 192 | 3.7935% | 0.3720% | 219.95 ms |
| Two-rate POD/DG | 192² / 216 | 3.5842% | 0.2846% | 187.94 ms |

The 192² run peaked at fine step 1. All 217 states had positive density and pressure, and the maximum boundary-corrected conservation defect was 1.94 × 10⁻¹³ or less. POD/DG was faster in all nine randomized timing blocks, giving **1.17×** speedup from the two medians. Both solvers returned 25 full fields on the 512² output grid. The 186²/216 setting also won all nine paired runs (3.6753% error, 188.82 ms). Mesh selection used this shock. [Nine-block timings](results/two-rate-target-timings.json)

The sweep covered six meshes from 174² through 204² and 192, 216, 240, 264 and 288 fine steps. Every successful trajectory was checked at initialization and at every step on all eight shocks. For times between the 1,152 reference steps we took a partial SSPRK2 step from the preceding 512² DG state at the requested time. The reference trajectory continued on its original time grid. Eligibility requires error at most 5%, ringing strictly below 2%, positive density and pressure, and boundary-corrected conservation error at most 10⁻¹⁰ on **every** shock. The focused timing comparison used the same shared-eligibility rule. [Every-step extrema, field errors and failed configurations](results/two-rate-closing-audit.json)

![Accuracy versus speedup for coarse DG, two-rate POD/DG and POD/AE across the original, broad and fine-mesh timing campaigns](results/two-rate-full-gate.png)

**Two-rate POD/DG passed the full gate on the aggregate curve (26/26) and on each of the eight shocks.** The broad sweep’s per-shock coarse fronts contained 20–25 settings. Every point had a POD/DG configuration with both lower error and a shorter median runtime. The additional check retained every previously nondominated coarse mesh/step pair, including those displaced after retiming. All 28 distinct aggregate endpoints from the two campaigns had confirmed POD/DG wins.

Each setting in the broad mesh sweep has three warmed, randomly interleaved timings per shock. Two per-shock comparisons against 138² DG with 144 steps had overlapping block timings. We froze the fastest qualifying POD/DG candidate from the initial timings and ran 15 further randomized pairs. The 144²/192 POD/DG setting won 15/15 pairs on `shock_537006` and 14/15 on `shock_638060`, with median speedups of 1.12× and 1.05×. Both passed the one-sided paired sign test at 0.05. [Independent paired timings](results/two-rate-close-pairs.json)

The original panel preserves all 35 coarse DG, 23 POD/DG and 50 POD/AE settings. The middle panel reruns all 35 coarse DG settings, 53 qualifying POD/DG settings and the fastest qualifying archived POD/AE control. The latter uses a 6×6 shallow masked rational decoder with rank 12 and hidden width 24 on shock patches, local POD in smooth regions and DEIM flux sampling. The archived AE sweep also includes Q-DEIM, S-OPT and EQP sampling variants. The right panel shows the six POD/DG and three uniform DG settings timed in the fine-mesh campaign. All three coarse DG points have a faster, more accurate POD/DG witness on the aggregate curve and on each shock, with the witness winning all five timing blocks in each comparison. Dots show eligible settings, and lines connect each family’s nondominated points. Each panel compares runtimes measured within its own campaign. Speedups on the horizontal axis use the archived 512² DG reference times. [Archived AE comparators](results/two-rate-ae-comparators.json) · [Full timing blocks](results/two-rate-gate-timings.json)

To replay the gate and regenerate the figure from the published measurements, run `python two_rate_gate.py`. It writes the exact input and witness CSVs for the aggregate and eight per-shock checks under `runs/two-rate-full-gate/`. The optional `--checker PATH` cross-checks every witness against an independent script with the preflight CSV interface. [Gate results and witnesses](results/two-rate-full-gate.json)

To repeat the numerical checks and timings with the same thread settings as above, use the following commands.

```sh
python closing_mesh_study.py
python time_closing_mesh.py target
python time_closing_mesh.py full
```

The last command retimes all coarse DG and POD/DG settings and saves those measurements under `runs/`. To retime the frozen research AE in the full three-family panel, supply `--ae-study-dir` pointing to the four-quadrant research checkout containing `benchmark_gappy_flux.py` and its trained weights. With fresh three-family timings, run `python two_rate_gate.py --remeasure-close` to repeat the paired checks for any overlapping timings. Replaying the published gate uses the committed measurements and requires only this example’s dependencies.

### Lowering the worst final error across eight shocks

The most accurate settings in the previous sweep reached 2.011% worst final error with 264² uniform DG and 1.781% with 312² two-rate POD/DG. We extended the comparison through 384² uniform DG and 456² POD/DG. Each setting uses one mesh, time step and sensor threshold for all eight shocks. The error for each shock is the mean of four final relative spatial L¹ errors against 512² DG, one each for density, the two velocities and pressure. The worst error is the largest of the eight means.

![Paired final errors for each of the eight shocks against the historical and finer uniform DG controls](results/two-rate-worst-error.png)

Four separate calibration shocks (`shock_426001` through `shock_426004`) were used to screen mesh size, fine-step count and the density sensor threshold. The 360² and 384² meshes each had at least one inadmissible calibration run with 384 steps. With 576 steps the 384² mesh completed all four. We retained the original 6×6 trained POD basis and the same Rusanov flux. Lowering the refinement threshold from 20% to 8% also lowers the coarsening threshold from 10% to 4%, so more patches near a shock keep their DG states. The 456² run refines the 384² POD/DG mesh while holding the 8% threshold and 576 fine steps fixed.

At fixed 348² resolution and 384 fine steps, lowering the POD/DG refinement threshold reduced worst error from **1.414% to 1.256%**. Uniform DG on that mesh reached **1.080%**. At 384² and 576 steps, uniform DG reached **0.814%** and POD/DG reached **1.026%**. Refining POD/DG to 456² brought its worst error down to **0.618%**. It beat 384² DG in final error on every shock. The limiting case for all nine settings was `shock_638060`. These eight shocks were also used in previous studies.

| Method | Mesh / fine steps | Worst final error | Peak ringing | Mean solve time |
|---|---|---:|---:|---:|
| Uniform DG | 264² / 288 | 2.011% | 0.853% | 0.521 s |
| POD/DG, 20% threshold | 312² / 384 | 1.781% | 0.907% | 0.387 s |
| POD/DG, 8% threshold | 336² / 384 | 1.347% | 0.910% | 0.474 s |
| POD/DG, 20% threshold | 348² / 384 | 1.414% | 0.938% | 0.459 s |
| POD/DG, 8% threshold | 348² / 384 | 1.256% | 0.927% | 0.502 s |
| Uniform DG | 348² / 384 | 1.080% | 0.937% | 1.066 s |
| POD/DG, 8% threshold | 384² / 576 | 1.026% | 0.887% | 0.784 s |
| Uniform DG | 384² / 576 | 0.814% | 0.872% | 2.220 s |
| **POD/DG, 8% threshold** | **456² / 576** | **0.618%** | **0.886%** | **1.049 s** |

The 456² POD/DG solve was **2.12× faster** than 384² DG and won all 40 paired timings. On the limiting shock, an average of 14.4% of its 5,776 patches used full DG during advancement. That gives about 49,637 active coefficients per conserved field, compared with 147,456 cell values per field in 384² uniform DG. At the lower runtime budget, 348² POD/DG beat 264² DG in accuracy on all eight shocks and in runtime on seven by per-shock median. On `shock_638060`, 264² DG was faster.

The per-step audit includes initialization, native density and pressure positivity, boundary-corrected conservation and excess density-line total variation on the common 128² diagnostic grid. Timings include initialization, evolution and 25 complete 512² fields. The same machine ran both methods in five serial, randomized timing blocks with one numerical thread. Reported runtimes average the eight per-shock medians. [Calibration, per-shock audits and paired timing samples](results/two-rate-worst-error.json)

To render the figure from the packaged results, run `python worst_error_study.py plot`. To reproduce the experiment with the one-thread environment above, run the following commands from this directory.

```sh
python worst_error_study.py screen
python worst_error_study.py audit
python worst_error_study.py time --blocks 5
python worst_error_study.py report
```

## Reducing ringing at the shock interaction

The default is the revised **64-case rational autoencoder** with directionally limited slopes on 2 × 2 fine-cell subcells. It gave **2.74× online speedup** and **0.58% final density error** against 128² full DG in a four-run benchmark. Central excess density variation fell from 9.99% to 0.42%. Run `python refine_shocks.py` in the example environment to use the included 64-case weights and reproduce the benchmark. [64-case measurements](results/selected.json)

![Evolution of the central interaction, upper shock and excess density variation](results/ringing-comparison.gif)

The training-set comparison below used eight warmed runs in rotating order. All timings include 25 field outputs. Full DG takes 288 steps and all reduced models take 72. [Training-set comparison measurements](results/refinement.json)

| Rational DD-FEM variant | Coordinates | Online time | Speedup | Density error vs. 128² DG | Pressure error vs. 128² DG | Central excess variation |
|---|---:|---:|---:|---:|---:|---:|
| Original decoder, 64 training cases | 4,096 | 116 ms | 1.52× | 1.33% | 1.70% | 9.99% |
| Original decoder, 192 cases drawn as before | 4,096 | 115 ms | 1.53× | 1.27% | 1.57% | 9.48% |
| Original decoder, 192 cases with targeted coverage | 4,096 | 116 ms | 1.53× | 1.22% | 1.52% | 6.60% |
| Limited slopes, targeted data, 4 × 4 fine cells per subcell | 4,096 | 29 ms | 6.08× | 1.23% | 1.58% | 3.23% |
| Limited slopes, original data, 2 × 2 fine cells per subcell | 16,384 | 63 ms | 2.80× | 0.58% | 0.61% | 0.42% |
| Limited slopes, targeted data, 2 × 2 fine cells per subcell | 16,384 | 63 ms | 2.80× | 0.59% | 0.61% | 0.41% |
| Classical limited slopes, 2 × 2 fine cells per subcell | 16,384 | 46 ms | 3.85× | 0.29% | 0.32% | 0.32% |
| 128² full DG | 65,536 | 176 ms | 1.00× | — | — | 0.23% |

**What more training buys.** The original decoder reached its validation stopping criterion from all three initializations. Adding 128 independent local simulations from the same distribution improved normalized local test RMSE from 0.3318 to 0.3267. A second 192-case corpus used the same first 64 cases and 128 additional cases with a mix of grid-aligned, nearly aligned and random shocks, including perpendicular intersections. These additional local trajectories ran twice as long in CFL steps while retaining 13 output times. This corpus gave a local test RMSE of 0.3310 and a larger improvement in the global interaction. Local snapshot loss and global ringing rank the datasets differently. Both new fits used exactly the original case-disjoint validation and test sets, learning schedule, three restarts and train-derived field scaling. Both reached the validation plateau. [Original training](results/training.json) · [More cases from the original distribution](results/abundant-training.json) · [Targeted training](results/enriched-training.json)

**How the new reconstruction works.** Offline, project the rational decoder's 16 outputs onto two dimensionless linear slopes. This folds the projection into its output weights. Online, reuse those slopes on subcells covering 2 × 2 fine cells. Inside a 16 × 16 tile this gives 64 means per field. For each subcell, take the larger of the relative density and pressure ranges over its 3 × 3 neighborhood, dividing each range by the sum of its extremes. At values of 0.05 or above, the decoder supplies directional slopes. Elsewhere a centered difference supplies them. In each direction, minmod bounds the candidate slope by twice the adjacent one-sided differences and sets it to zero at a directional extremum. A common scale at the four corners maintains positive density and at least 95% of the minimum neighboring mean pressure. The reconstructed plane preserves each subcell mean. A compiled loop bypasses neural evaluation in smooth regions and for components with zero limited slopes in both directions. Flux assembly and time integration use the original conservative equations. The maximum conservation residual in the revised run is below 5 × 10⁻¹⁴.

**What counts as ringing.** In the central 60% of the domain along each axis, compute density total variation along every row and column. Sum the positive per-line excess above restricted 256² DG and divide by that reference's total variation. This is a diagnostic for localized excess variation, so pair it with shock width and refined-grid error. On the original upper cut, the revised model reduces normalized excess variation from 0.118 to 0.052 (128² DG gives 0.053). Its 10–90% shock width is 4.71 fine cells, between the original decoder's 4.24 and full DG's 5.69.

**Checks against finer meshes and rotated shocks.** Against 256² DG, original and revised 64-case density errors are 1.59% and 1.17%. Against 512² DG they are 2.34% and 2.12%. The classical control is closest to 128² DG, while its density errors against 256² and 512² DG are 1.98% and 2.91%. It spreads the front across 6.10 cells. Two additional tests rotated the quadrant states and both velocity components by +17° and −26° and shifted the intersection. The revised decoder reduced density error against 256² DG from 1.75% to 1.28% and from 1.90% to 1.46% respectively. The standard configuration informed reconstruction development. The two rotated cases were separate transfer checks. [Final comparison image](results/ringing-comparison.png)

## From local simulations to a global solve

1. **Generate local data.** Solve 64 independent 64 × 64 problems at the global fine-cell spacing. Half have one oblique shock and half have two intersecting fronts. Randomize orientation, intersection or front position, pressure ratios (2–7 per front), upstream state and bulk velocity. Retain the central four 16 × 16 tiles at 13 times, producing 3,328 training tiles. The surrounding cells provide initial and boundary context and a one-subcell input halo. Separate seeds generate 12 whole validation problems and 12 whole test problems. The global four-quadrant trajectory is reserved for the online benchmark.
2. **Train a reusable element.** Both models encode each conserved field by averaging 4 × 4 fine-cell blocks, giving 16 coordinates per field per tile. For POD we center each tile, balance the snapshot energy across fields, and include transposes by symmetry. Pivoted QR selects 15 observable modes from the 32 leading spatial fluctuation modes. The subcell averages determine their coefficients and the constant coefficient. This is a POD trial space with subcell-average test equations. For the sparse autoencoder, a hidden block reads eight neighboring mean differences, normalized by the local jump. It adds a learned zero-mean profile to the central subcell. Only that subcell's 16 fine outputs connect to the hidden block. The weights are shared across subcells and conserved fields, and transposed weights preserve x–y symmetry.
3. **Assemble globally.** Place 8 × 8 tiles on a 128 × 128 mesh. Each Runge–Kutta stage decodes the fine traces and integrates one Rusanov flux per fine face along each subcell boundary. Neighboring subcells use the same flux with opposite signs, including across tile boundaries. Interior fine faces cancel exactly in the subcell test equations. Both decoders currently reconstruct all fine cells for the common limiter. It bounds conservative components by neighboring subcell means, then contracts toward the mean if pressure falls below 95% of the smallest neighboring mean pressure. These operations preserve all four subcell means.
4. **Advance and verify.** The full-order DG(0) solver advances 65,536 conservative unknowns with SSP-RK2. Each DD-FEM model advances 4,096. Evaluate both the matched-step run (288 steps) and a run with four times the time step (72 steps). The 256 × 256 DG reference takes 576 steps, and its conservative variables are volume-averaged onto the comparison mesh before measuring error.

![Two actual training patches and the central tiles reconstructed by POD, tanh and rational autoencoders](results/local-training.gif)

## From local training to the global solve

```mermaid
flowchart LR
    A["64 local oblique and intersecting shock cases<br/>Retain four central 16 × 16 tiles per snapshot<br/>Fit POD or a decoder from subcell means"]
    B["Place 8 × 8 tiles on 128 × 128 cells<br/>Decode both traces at one tile face<br/>Use the same Rusanov flux with opposite signs"]
    C["Advance 4,096 conserved subcell means<br/>by a two-stage Runge–Kutta update<br/>Decode density and measure shock profiles"]
    A --> B --> C
```

## How the autoencoders were trained

Both decoders have one hidden layer, 16 hidden channels per subcell and field, and eight independent channels plus their transposes. Tanh has 200 trainable parameter entries. The rational variant has 232, including four activation parameters per independent channel. Its activation is φ(s) = (a s + c s² + d s³)/(1 + b s²), with b = 0.02 + softplus(r). The denominator is at least one for real inputs. All hidden weights, biases, output weights and rational coefficients are fitted. The encoder is fixed conservative averaging. [Boullé, Nakatsukasa and Townsend, *Rational neural networks*](https://arxiv.org/abs/2004.01902)

Training minimizes reconstruction error in the four conserved fields. The optimizer samples active stencils according to squared jump size after scaling each field, which gives stronger fronts more weight. Every 250 Adam updates we evaluate all active rows from the 12 validation simulations. After eight checks without a 0.2% relative improvement, the learning rate falls by a factor of 0.3. After two reductions, a further plateau stops the run and restores its lowest-validation-error weights. We repeat this independently for three initializations of each activation and select by validation error. The training curve uses a fixed monitor subset. The test and global runs have no role in checkpoint selection.

![Training and validation loss by initialization and activation](results/training-convergence.png)

Local scores divide the field-scaled reconstruction RMSE by the RMSE from piecewise-constant subcell reconstruction. A score of 1 means they tie. “Strong jumps” is the upper quartile of normalized stencil jumps in the separate test set.

| Activation | Selected update | Validation | Local test | Strong jumps on local test |
|---|---:|---:|---:|---:|
| Tanh | 17,000 | 0.3376 | 0.3414 | 0.3506 |
| Rational | 10,000 | 0.3278 | 0.3318 | 0.3431 |

The rational activation reduced the independent local-test error by 2.8% relative to tanh. The per-start histories, learning rates and stopping reasons are in the [training report](results/training.json). Both sets of trained weights and the POD decoder are in the [weight archive](results/weights.npz).

## Global accuracy and speed

![Unrotated Configuration 3 comparison of full DG, POD and the tanh and rational autoencoders, with density gradients, a shock cross-section and density errors](results/global-comparison.gif)

Errors are final relative spatial L¹ errors against the 128 × 128 full DG trajectory. The two velocity components have equal errors to the precision shown because Configuration 3 is symmetric under exchanging x and y. Times are end-to-end online medians over five warmed runs on macOS arm64 with one BLAS thread. They include encoding, SSP-RK2 stages, 25 full-field outputs and boundary accounting. Local data generation (0.79 s), fitting POD (0.054 s), the six autoencoder fits with validation (14.54 s), file I/O and rendering are outside the online times.

| Method | Steps | Online seconds | Speedup | Density | Each velocity | Pressure |
|---|---:|---:|---:|---:|---:|---:|
| Full DG | 288 | 0.172 | 1.00× | — | — | — |
| POD | 288 | 0.281 | 0.61× | 2.36% | 7.50% | 2.34% |
| Tanh AE | 288 | 0.529 | 0.33× | 1.29% | 2.11% | 1.49% |
| Rational AE | 288 | 0.457 | 0.38× | 1.33% | 2.09% | 1.70% |
| POD | 72 | 0.071 | 2.42× | 2.37% | 7.49% | 2.35% |
| Tanh AE | 72 | 0.134 | 1.29× | 1.29% | 2.11% | 1.49% |
| Rational AE | 72 | 0.116 | 1.48× | 1.33% | 2.09% | 1.70% |

The larger time step accounts for the online speedups on this mesh. Among the accelerated runs, POD is fastest, tanh has the lowest density and pressure errors, and rational has the lowest velocity error against the matched-grid DG. All saved densities and pressures are positive. After accounting for boundary fluxes the maximum absolute conservation residual across mass, both momenta, total energy and all saved times is below 1.4 × 10⁻¹⁴ for every reduced run.

### Shock width, ringing and mesh refinement

The upper cut at y = 0.91797 crosses the left-moving shock. Width is the distance between the 10% and 90% density levels in units of the 128-grid cell spacing. To quantify wiggles we sum the absolute density differences along the cut, subtract the absolute endpoint difference and divide by the nominal shock jump. It measures excess variation across the indicated interval, which can also contain physical gradients.

| Method | Density error vs. 256² DG | Pressure error vs. 256² DG | Shock midpoint x | Width (cells) | Excess variation / jump |
|---|---:|---:|---:|---:|---:|
| 256² DG, restricted | — | — | 0.33148 | 3.13 | 0.044 |
| 128² full DG | 1.70% | 1.78% | 0.32895 | 5.69 | 0.053 |
| POD, 72 steps | 3.79% | 3.74% | 0.32398 | 7.36 | 0.061 |
| Tanh AE, 72 steps | 1.42% | 1.75% | 0.32912 | 4.17 | 0.103 |
| Rational AE, 72 steps | 1.59% | 2.06% | 0.32972 | 4.24 | 0.118 |

Both autoencoders give a sharper front and a midpoint closer to the refined DG result than POD. The rational profile has the largest excess variation on this cut. Its local reconstruction advantage therefore does not establish a reduction in global ringing. DG(0) itself diffuses the shock, as the change in width with refinement shows. [Final comparison frame](results/global-comparison.png)

As an independent verification, a Sod discontinuity with its normal at 30° to the x-axis was evolved to t = 0.06. We compare the central square with the exact Sod solution rotated into the wave-normal direction. Full DG density error falls from 6.01% on 64² to 4.73% on 128². For POD, tanh and rational the corresponding 128² errors are 5.57%, 5.02% and 4.98%. The full report includes the corresponding coarse-grid errors, tangential velocity checks, wall-clock samples, independent mesh comparisons, individual conservation balances and pressure minima. [Benchmark measurements](results/benchmark.json)

## Reproduce

From this directory with Python 3.11 or later, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pytest
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python benchmark_quadrants.py
python animate.py
python refine_shocks.py
python animate_refinement.py
python -m pytest -q ../../tests/test_four_quadrant.py
```

To repeat the optional 192-case training comparisons, run `python refine_shocks.py --compare-training`. The default run reads only the 64-case weight archive.

The benchmark writes weights and JSON reports to `results/` and compressed trajectories to `runs/`. The renderer uses those trajectories for both GIFs and the training history for the convergence figure.
