# Density current with adaptive residual sampling

**The sampled DD-LS-ROM took 0.213 s versus 0.171 s for matched active
full order (0.80× speedup).** Both use the same patch screening and 96
vertical modes. The active full-order solver was faster and slightly more
accurate in this test.

[View the animation](Density-Current-Hyper-Grids.gif) · [Recorded trials and sample indices](results.json) · [Reproduction commands](../../README.md#5-reproduce-the-density-current-and-sample-locations)

![Two density currents on 12.8 km training domains and a DD-LS-ROM prediction on a 25.6 km domain. Insets show the 64-cell and 16-point sampling patterns.](Density-Current-Hyper-Grids.gif)

Two training simulations each cover 12.8 km × 6.4 km through 600 s.
DD-LS-ROM reuses the same 48 local modes per field across a 25.6 km × 6.4 km
domain through 900 s. The initial cold bubble has a different amplitude
and radius in each run. All grids have 50 m cells and 8 × 8-cell patches.

| Run | Temperature perturbation | Horizontal radius | Grid | Patches |
| --- | ---: | ---: | ---: | ---: |
| Training A | −13 K | 3.7 km | 256 × 128 | 512 |
| Training B | −17 K | 4.3 km | 256 × 128 | 512 |
| Prediction | −15 K | 4 km | 512 × 128 | 1,024 |

The [ERF density current](https://github.com/erf-model/ERF/tree/42fb830f15b2d6f05d0110dfd4cb0678bb81c852/Exec/CanonicalTests/DensityCurrent)
inspired this standalone Boussinesq experiment. The solver advances potential
temperature anomaly and vorticity on a closed half-domain with a symmetry
plane at the left. It uses 75 m²/s viscosity and diffusivity. The initial
bubble is centered 3 km above the ground with a 2 km vertical radius.
All reference fields and timings come from this example's own solvers.

## From local training to the global solve

```mermaid
flowchart LR
    A["Release two cold bubbles on 12.8 km domains<br/>Collect temperature anomaly and vorticity<br/>on 8 × 8 patches, fit 48 modes per field"]
    B["Tile the 25.6 km domain with 1,024 patches<br/>Neighbor stencils exchange field values<br/>A domain-wide streamfunction solve<br/>couples vorticity to velocity"]
    C["Advance both fields in patch coordinates<br/>Reconstruct the temperature anomaly<br/>Track the current front and wall rise"]
    A --> B --> C
```

## Wall impact without retraining

The [wall-impact experiment](../WALL.md) continues the simulation until the current reaches the right wall. It includes the original and optimized solvers, two domain widths and a separate error measurement in the last 800 m.

## Performance through 900 s

| Solver | Median time | Final relative L² error | Peak relative L² error |
| --- | ---: | ---: | ---: |
| FP32 full grid | 0.563 s | 0.05671% | 0.06001% |
| FP32 full order on active patches | 0.171 s | 0.05715% | 0.06045% |
| DD-LS-ROM on active patches, all cells | 0.214 s | 0.06224% | 0.06243% |
| DD-LS-ROM with adaptive sampling | 0.213 s | 0.06203% | 0.06223% |
| DD-LS-ROM with sampling and a smaller time step | 0.276 s | 0.03432% | 0.03607% |

The ratio is `matched_active_full` time divided by `sampled_dd` time.
Against the unscreened FP32 grid with 128 vertical modes the ratio is 2.64×.
That comparison includes screening and vertical truncation. There was no
additional speedup from local projection here. Sampling reduced residual
cell evaluations by 15.7% on active patches and changed the median by less
than 1 ms, within timing variation.

The Apple Silicon benchmark uses one warm-up and seven timed runs per
configuration. Times include initialization and 181 reconstructed temperature
fields in memory. They exclude training, compilation, loading, offline
operator construction, validation and rendering. The archived JSON preserves
the six FP32 cases from the original benchmark. Repeated timings vary by
machine and load.

Errors compare the entire temperature anomaly field with an independent
FP64 full-grid SSPRK3 solution using a 0.5 s step. Peak errors use 5 s
samples. The sampled solution's maximum relative integral drift was
3.98 × 10⁻⁷. Both fronts reached 16.10 km using the rightmost −1 K crossing
in the bottom 500 m. The benchmark uses this one test case to compare
solver parameters. Other initial conditions require separate validation.

## How the sampling works

Training collects state and derivative snapshots every 5 s. Each field's
basis includes the constant mode. Pivoted QR on 16 joint residual modes
chooses 16 sites. Least squares on 10 modes maps their residuals into the
state basis. Site indices in the JSON use 8 × x + z within each patch.

Every 5 s the solver adds face neighbors of active patches whose largest
absolute coefficient exceeds 0.001 after scaling vorticity by 100. The
active full-order control uses cell values instead. Active patches stay
active. When the maximum scaled field magnitude in a patch and its face
neighbors exceeds 0.0001, the solver evaluates all 64 residuals. Elsewhere
on active patches it samples 16. The movie shows the actual stencil choices
from a replay checked against the timed prediction.

The FP32 full grid uses all 128 vertical sine modes. The active controls
and sampled model use 96. The auxiliary single_dd case in the JSON uses
128 modes and a 0.000001 activation threshold. Horizontal elimination
retains the full domain boundary. The main native runs use three RK4
steps per 5 s interval, and the smaller-step run uses four. The solver
forms sine tables and elimination factors in double precision before
converting them to single precision.
