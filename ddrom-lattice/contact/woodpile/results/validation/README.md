# 8 × 8 woodpile validation

**The complete workflow passed.** An independent sequential run of [commit f0e4ff6](https://github.com/llnl/bu-nm-rom/commit/f0e4ff6dca890b41cbec9bc5e5bc606a1941c6a2) produced **4.15× online speed-up**, **1.24% load-curve error** and **1.98% final displacement error** through 50% compression. The first detected contact involved layers 3 and 5. Both onset intervals matched the published ones.

![Sequential FEM and DD-FEM reaction curves and signed relative force error](comparison.png)

[Run comparison](comparison.csv) · [All 80 matched observations](measurements.csv) · [Sequential movie](serial/woodpile.mp4) · [Six-layer sections](serial/layers.png) · [Solver audit](serial/audit.json)

## Reproducibility

| Path | FEM (s) | DD-FEM (s) | Ratio | Load-curve error | Final field error | Final force, FEM / DD-FEM (N) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Published checkpoints | 5,683.54 | 1,149.84 | 4.94× | 1.242% | 2.005% | 1,056.36 / 1,074.72 |
| Clean sequential run | 4,796.57 | 1,156.73 | 4.15× | 1.237% | 1.980% | 1,056.36 / 1,074.99 |
| Packaged model, overlapping jobs | 5,275.72 | 1,201.84 | 4.39× | 1.250% | 1.987% | 1,056.34 / 1,074.97 |
| Retrained model, overlapping jobs | 5,275.72 | 1,220.15 | 4.32× | 1.233% | 1.984% | 1,056.34 / 1,074.35 |

Across the three new comparisons, DD-FEM was **about 4× faster online** with roughly **1.25% load-curve error**. The two overlapping comparisons shared one FEM reference. The range of observed timings reflects different run conditions.

- **Published checkpoints** use the original full-precision fields, including the training coupons. The independent reconstruction matched the 20 published load entries. Repacking the model reproduced all four input archives and the manifest byte for byte. Regenerating the six PNGs, GIF and MP4 matched the published files [by SHA-256](reproduced_sha256.json).
- **Clean sequential run** used a fresh checkout and a new case directory. The published `bash run.sh all serial` returned exit code 0. Both timed 8 × 8 solves ran sequentially after the other simulation jobs had finished. [Execution log](serial/run.txt)
- **Overlapping jobs** used one additional independently computed FEM trajectory for both comparisons. The two earlier launchers for coupon training and FEM reported shell parsing errors after saving the final outputs. Their script had changed during execution. These checks used the completed checkpoints only after validating their histories, loads, onset searches and residuals. The separate clean run completed without this issue.

The DD-FEM prediction uses the local training data and its own state. The 8 × 8 FEM trajectory supplies the reference after prediction. The published and clean runs used identical FEM settings, 20 target load levels, four IPC threads and one BLAS thread. Model setup, training, checkpoint I/O, verification and separate contact-onset searches are excluded from the reported times. Online enrichment is included.

## Where the timing changed

- Full FEM took **15.6% less time** in the clean run. DD-FEM took **0.6% more time**. Full FEM nonlinear evaluations fell from 3,648 to 3,571. DD-FEM evaluations went from 2,754 to 2,755.
- Of the 887.0 seconds saved by FEM, 375.0 seconds came through 35% compression and 511.9 seconds came afterward. In that later portion, projection and factorization time fell from 1,980.6 to 1,573.8 seconds, with 1,455 factorizations versus 1,522 previously. These counters locate the changes. They do not isolate hardware scheduling or numerical path effects.
- The clean 6 × 6 coupon reached 33.75% compression without the two intermediate steps at 32.8125% and 33.125% in the archive. Consequently the illustrated weld and span had 348 and 560 training columns, respectively, compared with 380 and 608 in the archive. The initial retained ranks of 184 and 130 were unchanged. All cases used 440,104 of 589,824 material quadrature points. The sampled locations can vary after retraining.

## Accuracy and contact

The load-curve error is the Euclidean norm of the difference between two vectors of 20 reactions each divided by the norm of the FEM reaction vector. The displacement error counts each physical node once after reflecting the modeled quarter. The sequential final reaction was **1.76% above FEM**. The plot omits signed relative error at zero load.

| Check | Sequential full FEM | Sequential DD-FEM |
| --- | ---: | ---: |
| First parallel-filament contact | (26.625%, 26.750%] | (26.750%, 26.875%] |
| Active layer pairs at 50% | 1–3 and 3–5 | 1–3 and 3–5 |
| Intersections in saved reflected surfaces | 0 | 0 |
| Minimum gap among active parallel contacts at 50% | 1.441 µm | 1.436 µm |
| Smallest reported element Jacobian bound | 1.09 × 10⁻⁴ | 8.92 × 10⁻⁵ |
| Maximum normalized equilibrium residual | 1.90 × 10⁻⁷ | 1.86 × 10⁻⁸ projected |
| Maximum relative top/bottom force imbalance | 1.99 × 10⁻⁵ | 8.29 × 10⁻¹¹ |

The fine onset search uses 0.125 percentage-point increments. Contact means an active load-bearing stencil between nonadjacent parallel layers within a 1.5 µm barrier. The positive gaps are consistent with this definition. All saved states had positive element bounds. The small minimum values indicate severe local distortion. This test measures agreement on one mesh and symmetry class. It does not establish mesh convergence or validate the constitutive model against a physical experiment.

All eight local basis additions were reconstructed in each case. The sequential run ended at 38,918 coordinates versus 315,562 in FEM. Its maximum reconstructed subspace error was 1.14 × 10⁻¹¹. Reduced equilibrium is measured after projection. The [checks](serial/checks.csv) also record the unresolved nodal force. All displayed training and test cross-sections use the same y = 0 plane, with nonzero visible area for all six plies in every saved frame.

## Reproduce the clean run

Follow the [environment setup](../../README.md#reproduce-the-example) in the
woodpile directory. These measurements used macOS on Apple silicon, Python
3.13.5, NumPy 2.3.4, SciPy 1.16.3, IPC Toolkit 1.6.1, Matplotlib 3.10.6
and Numba 0.62.1. Run each command from that directory. Use a new case
name if the target directory already exists.

```bash
python check.py
bash run.sh all serial
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python validate_fields.py serial
```

The first command checks the packaged data and the published comparison
without rerunning the loading paths. The second trains the small models,
runs DD-FEM and full FEM in sequence, verifies the results and regenerates
the visuals in `runs/serial/figures/`. The [additional field checks](../../validate_fields.py)
read the full-precision displacement and platen multiplier checkpoints.
They reassemble full FEM equilibrium at every prescribed level and write
`runs/serial/independent.csv` and `runs/serial/validation.json`.

[All four comparisons](comparison.json) include the history hashes. The
case directories contain the corresponding histories, onset searches and
equilibrium checks. The [sequential settings](serial/protocol.json) and
[full FEM settings](serial/fem_protocol.json) document the two solves.
The full checkpoint arrays stay local and can be regenerated with the
commands above.
