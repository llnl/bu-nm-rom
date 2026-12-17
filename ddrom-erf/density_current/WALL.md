# Density current hitting the right wall with a frozen DD-LS-ROM basis

[See how the two training runs, patch coupling and temperature reconstruction produce the wall-impact prediction.](results/README.md#from-local-training-to-the-global-solve)

**Optimized DD-LS-ROM achieved 0.72× on 12.8 km and 0.82× on 25.6 km
against optimized active full order.** With the same screening and 96
vertical modes, full order was faster on both domains.

The two 600 s training runs stop 2.79 km and 0.99 km short of the right wall.
The maximum absolute temperature anomaly in their last cell column is below
1.2 × 10⁻²¹ K. The wall is already impermeable and free-slip with zero normal
temperature flux in both training and testing. The experiment tests whether the same basis can predict a wall interaction absent from training.

Both tests use the original −15 K release with a 4 km horizontal radius,
50 m cells, 6.4 km height, and 48 shared modes per field on 8 × 8 patches.
No test frames enter the basis or the residual sampling plan. Strong patches
use all 64 residual cells and weak active patches use 16. The model retains
the original activity screening and 96 vertical streamfunction modes.

## Optimized wall-impact experiment

![The cold current stops short of the right wall during training. In the 25.6 km test, the current hits the wall and rises 5.125 km.](results/wall/optimized/Wall-impact.gif)

[View the optimized animation](results/wall/optimized/Wall-impact.gif) · [Final frame](results/wall/optimized/Wall-impact.png) · [Seven-run measurements](results/wall/optimized/wall.json) · [12.8 km history](results/wall/optimized/history256.csv) · [25.6 km history](results/wall/optimized/history512.csv)

Compared with the original DD-LS-ROM, the optimized version took 34% less time on the small domain and 36% less on the large domain. Both predictions retained the original impact times and final heights. The same 48 modes per field, residual samples, activation criteria and 5 s output cadence were used. Errors below compare all saved frames to the same independent FP64 reference. The near-wall region spans the final 800 m from impact onward.

| Domain | Final relative L² error, original → optimized | Peak relative L² error, original → optimized | Peak near-wall error, original → optimized |
|---|---:|---:|---:|
| 12.8 km | 0.0819% → 0.0337% | 0.0861% → 0.0618% | 0.1275% → 0.1181% |
| 25.6 km | 0.3963% → 0.0328% | 0.4170% → 0.0527% | 0.1014% → 0.0757% |

### Runtimes from the same benchmark session

| Domain | Original DD-LS-ROM | Optimized DD-LS-ROM | Original full grid | Optimized full grid | Optimized active full order |
|---|---:|---:|---:|---:|---:|
| 12.8 km | 0.2765 s | 0.1821 s | 0.3658 s | 0.2420 s | 0.1307 s |
| 25.6 km | 0.7593 s | 0.4832 s | 1.3017 s | 0.8781 s | 0.3979 s |

| Domain | vs optimized active full order | vs previous DD-LS-ROM | vs original full grid | vs optimized full grid |
|---|---:|---:|---:|---:|
| 12.8 km | 0.72× | 1.52× | 2.01× | 1.33× |
| 25.6 km | 0.82× | 1.57× | 2.69× | 1.82× |

All five configurations ran in randomized order with one warm-up and seven measured trials each on Apple Silicon. The medians include initialization and all reconstructed temperature fields in memory. The original RK4 timings were measured again for this comparison. Both full-grid controls evaluate all cells and retain all 128 vertical modes. The active full-order control skips inactive patches, uses 96 vertical modes and avoids reduced projection. It remains faster than DD-LS-ROM on both grids. The results measure the combined method and do not isolate savings from projection alone.

### Numerical changes and checks

The experimental `rk9` option denotes **nine stages**. It advances one 5 s step in place of three RK4 substeps, cutting the number of right-hand-side evaluations and streamfunction solves from 12 to 9. The fast path also computes four adjacent fluxes at once, blocks the output transpose, and stops scanning a patch once it passes the activation threshold.

The custom tableau in `single.cpp` was constructed by solving the explicit Runge–Kutta order conditions through order five for quadratic systems, with the degree-nine Taylor polynomial for linear evolution. The coefficient fit used algebraic conditions only. Several candidates were compared on these two runs, so these are benchmark results on the selected cases. The order conditions apply within a step with fixed active sets and sampling. They do not establish convergence order across switches or stability for different flow speeds and grid spacings. The original RK4 method remains the default.

Follow the [setup instructions](../README.md#5-reproduce-the-density-current-and-sample-locations) and run `python prepare.py` once in this directory if the training files are missing. The default command recomputes the reference. Add `--reuse-reference` to the first line to reuse the original wall trajectories when inputs are unchanged.

```sh
python wall.py --optimized
python verify_wall.py
python wall_movie.py --optimized
```

New runs write to `wall_output/optimized/`. The archived results stay in `results/wall/optimized/`. The verifier checks the tableau, input hashes, full trajectory replay, sampling counts, wall heights, contact times and independent error calculations.

## Original RK4 wall experiment

[Final frame](results/wall/Wall-impact.png) · [Timings, basis hashes and diagnostics](results/wall/wall.json)

| Domain width | End | First impact, both solvers | Global error at impact | Global peak after impact | Peak in last 800 m after impact | Final global error | Final height, both solvers |
|---|---:|---:|---:|---:|---:|---:|---:|
| 12.8 km | 1,200 s | 725 s | 0.0513% | 0.0861% | 0.1275% | 0.0819% | 5.175 km |
| 25.6 km | 2,100 s | 1,590 s | 0.1846% | 0.4170% | 0.1014% | 0.3963% | 5.125 km |

Impact is the first 5 s output with an anomaly at or below −1 K in the
last cell column within the lowest 500 m. Height is the highest cell center
in that column meeting the same threshold. Errors are relative L² norms
of potential temperature anomaly against an independent FP64 full-grid
SSPRK3 solution at Δt = 0.5 s. The strip uses its own reference norm.
The maximum pointwise wall errors after impact were 0.0218 K and 0.0046 K.
Full histories are available for [12.8 km](results/wall/history256.csv)
and [25.6 km](results/wall/history512.csv).

## What the timings show

| Width | FP32 full grid | FP32 active full order | FP32 DD-LS-ROM | Speedup over full grid | Peak DD-LS-ROM difference from FP32 full grid |
|---|---:|---:|---:|---:|---:|
| 12.8 km | 0.356 s | 0.204 s | 0.260 s | 1.37× | 0.0612% |
| 25.6 km | 1.271 s | 0.629 s | 0.742 s | 1.71× | 0.0484% |

All three native solvers use RK4 with three steps per 5 s output interval.
The full grid uses 128 vertical modes. The active full-order control uses
96 and skips inactive patches. That control was faster than DD-LS-ROM in both
tests. The timings measure the combined algorithm. Each median uses seven
trials after one warm-up, including initialization and temperature output
in memory, excluding training, operator setup, compilation and plotting.

On the larger domain the FP32 full grid itself reached 0.4122% peak error
against the FP64 reference. Its much smaller direct difference from DD-LS-ROM
shows why the total error cannot be attributed to basis reduction alone.
These comparisons use the standalone ERF-inspired Boussinesq solver.

## Reproduce on macOS or Linux

Use the [native build environment](../README.md#native-kernels) and FFmpeg. Run these commands in this directory.
If modes.npy, gram.npy and training0.npy through training1.npy are missing,
run `python prepare.py` once to recreate the original training set. Skip that
step to reuse the saved basis exactly.

```sh
python verify.py
python wall.py
python wall_movie.py
```

The scripts write to wall_output/ and leave the original 900 s case intact.
Use `python wall.py --reuse-reference` only for unchanged reference inputs.
