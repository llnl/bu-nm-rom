# What the existing tracer solver still does best

We ran the original [LLNL tracer implementation](https://github.com/llnl/bu-nm-rom/tree/edf049323246c5d62880e4b270b9c7fe79e55db0/ddrom-erf/tracer)
and selected joint LSPG configurations in 31 new paired rounds. These rows
answer a different question from the complete coarse-grid Pareto test.
A win at one tolerance does not establish dominance over a curve.
Both the relative space–time error against the native RK3 solution and
the error against exact transport must meet each tolerance below.

### Fastest qualifying rows in this comparison

Times are online medians in milliseconds. The last column counts rounds
where joint LSPG beat the fastest qualifying refitted upstream method.
The coarse column shows the selected coarse control at the tolerance.

| Case | Tolerance | Upstream refit | Joint LSPG | Coarse | Joint wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single, 80 steps | 1% | **0.793** | 1.468 | 2.271 | 0/31 |
| Single, 80 steps | 10% | **0.714** | 0.722 | 0.837 | 11/31 |
| Eight, 80 steps | 1% | 19.834 | **16.557** | 29.506 | 31/31 |
| Eight, 80 steps | 10% | 19.834 | **9.447** | 13.066 | 31/31 |
| Eight, 800 steps | 1% | — | — | — | — |
| Eight, 800 steps | 10% | 133.443 | **33.047** | 47.611 | 31/31 |

The upstream NumPy solver skips four exactly empty height bands in
the single-plume case. Ranks 12 and 8 led at 1% and 10% respectively.
The 10% timing margin was just 0.009 ms. Rank 8 also had lower errors
(1.76% native and 2.06% physical) than the selected joint row
(6.29% and 6.53%). All bands are active for the eight-plume cases.

At the **same 8 × 8 rank 12**, upstream vs joint measured 0.793 vs
1.468 ms, 19.834 vs 19.928 ms and 133.443 vs 49.344 ms respectively.
The second result is close. Joint had lower errors in all three pairs.
Its faster 10% long-run configuration trades accuracy for speed, with
8.33% and 8.93% errors vs 2.57% and 3.32% for upstream. No selected
long-run configuration met both 1% tolerances. Even the fine Fourier
solver differed from exact transport by 1.89%.

Other local tests overlapped part of the long run. The last three rounds
were slower overall. Computing medians from just the first 28 changes
every long-run median by under 1.1% and leaves the winners unchanged.
All 31 rounds are retained.

## What was held fixed

- Same 12 local training parents, fitted POD columns and 8 × 8 patches for
  the uniform rank-12 comparison. The upstream implementation projects
  the spatial rate and uses the RK3 time map. Joint LSPG fits the discrete
  residual. Each method uses its own interface coupling. We also timed
  upstream ranks 6, 8, 16 and 24 and selected mixed-size or uniform joint
  configurations from the broader sweep.
- Every solver returns full FP64 fields including the initial frame.
  The two 80-step cases return all 81 fields. The 800-step case returns
  201 fields at stride four. Upstream carries reduced coordinates through
  ten blocks with no re-projection. Its NumPy and serial C++ paths decode
  all steps before selecting frames. The additional C++ saved-frame adapter
  decodes only returned states. Each C++ path agreed with NumPy to an
  absolute tolerance of 2 × 10⁻¹².
- One math thread, two warm-up rounds and 31 rounds in shuffled order per
  case. Median online times include initial projection, integration,
  reconstruction and coarse-grid transfer. Initial data, training,
  assembly, compilation and scoring are outside the timer. The setup
  column measures construction separately and includes C++ builds.
  Speedup uses the paired fine Fourier median. Full rank upstream recovered
  a random 32 × 32 CSR trajectory with 5.27 × 10⁻¹⁵ relative error.
- The original four-donor basis was selected with the eight-plume target.
  The frozen rows reproduce the published final errors (1.898%, 0.960%,
  3.833%) and are ineligible for the table. The [published benchmarks](https://github.com/llnl/bu-nm-rom/blob/edf049323246c5d62880e4b270b9c7fe79e55db0/ddrom-erf/tracer/results/README.md)
  include parallel decoding, a sparse reference and 801 long-run states.
  Their 5.23× and 4.76× parallel speedups stay separate from these serial
  measurements.

## Reproduce

Use the example's Python environment with threadpoolctl and a C++17
compiler. The upstream build also needs OpenMP outside macOS. From this
directory, point LLNL at the repository root containing the joint example.

```sh
python compare.py --llnl "$LLNL" --out replayed
```

To run from a separate study, append `--study "$STUDY"` where STUDY
contains `replay.py`, `problem.py` and `results/`. In that case LLNL
can be a clean checkout of the pinned revision. Supply a new output path
for every run. The harness checks upstream source hashes, full-order
recovery and agreement with the archived study errors before timing.
The [scores](results/matched.csv) store error fractions, with separate
[raw rounds](results/timings.csv) and [environment details](results/provenance.json).
