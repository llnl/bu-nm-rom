# Advecting isentropic vortex performance

Against a full-order solver that also screens patches, DD-LS-ROM was
**1.18× faster for 64 vortices and 2.47× faster for 512 vortices** on
2048² with RK3 on both sides. The active full-order solver was more
accurate. The original 13.33× and 6.23× figures below compare a two-stage
ROM with an unscreened three-stage solver.

## From local training to the global solve

```mermaid
flowchart LR
    A["Periodic local vortex simulations<br/>Vary core size, position and circulation<br/>Fit POD to 8 × 8 patches of density<br/>and the two staggered momenta"]
    B["Place the bases on a 256 × 256 grid<br/>In the mixed-core case, select 3, 64 or<br/>160 modes per patch. Neighbor values<br/>enter the interpatch flux stencil"]
    C["Advance the coupled patch coordinates<br/>Reconstruct density and momenta<br/>Compare density deficit and the rank map"]
    A --> B --> C
```

![A density-deficit snapshot and one retained patch from the smooth-vortex training set](training-patch.png)

Step 24 of the first [smooth-vortex training case](../adaptive_train.py) shows the density deficit. The crop follows the 8 × 8 patch grid used for POD.

## Active full-order comparison

[Paired measurements](active_results.json) are median seconds for 96 steps
on Apple Silicon with Accelerate and dispatch. Each solver returned only
the final state. Three trials rotated the order after a two-step warm-up.
The timings include mask selection or initial basis screening and exclude
training, compilation and operator setup. Both ratios divide active RK3
time by the indicated ROM time within this run.

| Vortices | Full RK3 | Active RK3 | ROM RK3 | RK3 ratio | ROM history | History ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 7.4462 | 0.7321 | 0.6199 | 1.18× | 0.4889 | 1.50× |
| 512 | 8.0662 | 4.0935 | 1.6605 | 2.47× | 1.2208 | 3.35× |

| Vortices | Active RK3 density error | ROM RK3 density error | ROM history density error | Active RK3 patches updated | ROM RK3 patches at rank 64 | Nonlinear patches per stage (both RK3 solvers) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.207% | 0.813% | 0.800% | 8.19% | 4.04% | 2.20% |
| 512 | 0.205% | 0.813% | 0.801% | 65.35% | 32.36% | 17.59% |

Errors are final relative L² errors in density deficit against unscreened
RK3. Relative drift in total mass and each momentum stayed below 10⁻¹¹.
The control uses the same 8 × 8 patches, perturbation norm cutoff (0.0025)
and nonlinear amplitude threshold (0.03). It retains all 192 unknowns
per updated patch and evaluates nonlinear corrections at all 64 sites
when triggered. It keeps a one-patch guard around every patch that has
crossed the norm cutoff, freezes the exterior and imposes zero perturbation
flux across the mask boundary. The ROM instead advances three means on
quiet patches, switches rank each step and samples 28 sites when triggered.
The two methods select their own patches. These ratios include differences
in mask coverage and sampling, so they cannot isolate the local basis alone.
The history column also changes the time integrator.

## Videos

![Eight moving vortices and the patches that switch between 3 and 64 modes.](ERF-DD-FEM-Vortex-Local.gif)

<details>
<summary>Mixed-core animation and moving rank map</summary>

![Four sharp and four smooth vortices move across the grid. The rank map tracks patches with 3, 64 or 160 modes.](ERF-DD-FEM-Vortex-Mixed.gif)

</details>

- [Eight smooth vortices](ERF-DD-FEM-Vortex-Local.gif) shows the first row
  of the smooth-vortex scaling table. The animation saves all 97 states in a separate run. The
  displayed benchmark returns only the final state.
- [Four sharp and four smooth vortices](ERF-DD-FEM-Vortex-Mixed.gif) shows
  patches switching among 3, 64 and 160 modes. This separate accuracy test
  reached 0.544% final density-deficit error. The speedups below apply only
  to the smooth-vortex solver.

## Smooth-vortex scaling

Times are medians in seconds over three trials. Both DD-LS-ROM columns use
28 nonlinear flux samples per active patch. The three-stage column uses
the original RK3 integration. The two-stage column uses RK3 for startup
and the previous state thereafter. Error is the final relative L² error
in density deficit for the two-stage solver.

| Grid | Vortices | Full grid | Three stages | Speedup | Two stages | Speedup | Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256² | 8 | 0.2440 | 0.0567 | 4.31× | 0.0397 | 6.14× | 0.801% |
| 512² | 16 | 0.4444 | 0.1370 | 3.24× | 0.1023 | 4.34× | 0.800% |
| 512² | 32 | 0.4814 | 0.1733 | 2.78× | 0.1283 | 3.75× | 0.801% |
| 1024² | 32 | 1.4037 | 0.2902 | 4.84× | 0.2213 | 6.34× | 0.800% |
| 1024² | 128 | 1.7132 | 0.4892 | 3.50× | 0.3634 | 4.71× | 0.801% |
| 2048² | 64 | 6.7394 | 0.6324 | 10.66× | 0.5057 | 13.33× | 0.800% |
| 2048² | 512 | 7.5633 | 1.6404 | 4.61× | 1.2144 | 6.23× | 0.801% |

![Paired speedups at decreasing and constant vortex density](ERF-DD-FEM-Local.png)

The full-grid baseline is the standalone parallel C++ solver with fused
RK updates. All methods advance 96 steps of 0.5 ms. The reduced timings
include initial basis screening. Training, compilation, operator assembly,
plotting and file I/O are excluded. The benchmark rotates execution order
after warmup. These measurements used macOS with Accelerate and libdispatch.

These layouts repeat the same eight-vortex cluster along a diagonal or
across the entire domain. The similar errors reflect that construction.
On the shifted test with changed radii and strengths, two-stage density
error was 0.813%. Final relative mass and momentum drift stayed below
3 × 10⁻¹⁶ in the scaling runs.

## Accuracy limits

The fast settings gave 1.25% density-deficit error at 384 steps on the
256² grid. Using 32 samples, a 0.0005 rank threshold and a 0.008 nonlinear
threshold reduced that error to 0.741%. The table does not measure this
tighter configuration. The separate mixed solver achieved 0.423% density
error against the archived 10-step sharp-core ERF regression.

## Reproduce and inspect

Follow the [native build instructions](../../README.md) and run these commands from
the vortex directory. The scaling study requires several GB of memory.

```bash
python bench_active.py
python bench_local.py
python plot_local.py
python local_movie.py
python validate_local.py
python mixed_movie.py
```

Use `python bench_active.py --grid 256` for a smaller check. The default
writes both 2048² layouts to `active_results.json` beside the script.
It checks the all-active limit against full RK3 and verifies that uniform
wind stays unchanged with no active patches.

[Individual trials, medians and field errors](local_results.json) ·
[Longer, shifted and mixed-core validation](local_validation.json)
