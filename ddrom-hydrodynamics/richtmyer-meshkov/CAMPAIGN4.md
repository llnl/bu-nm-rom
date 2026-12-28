# Fourth-case timing, scoring and Pareto comparison

Use [campaign4.py](campaign4.py) for the fourth case. The earlier [benchmark.py](benchmark.py) selects another physical case and supplies the common module order and thread settings. The [single-method runner](VORTICITY.md) can save a complete dense trajectory for any of 14 selected methods. This campaign runner evaluates **all 104 reduced IDs**, ten coarse DG meshes and one fine DG reference.

Use Python 3.11 or newer, an installed C11 compiler available as `cc` and the [example dependencies](requirements.txt). Run the commands from this example directory. Use a fresh output location, reserve at least 1 GB of free disk space and keep the machine idle for the timed rounds.

```sh
python -I -B campaign4.py verify
python -I -B campaign4.py sweep --output fourth-replay
```

The first command checks packaged inputs, restored native source hashes, local includes and the timing schedule using the standard library. The second runs all three timed rounds and then scores the trajectories. It creates the output directory. An unsuccessful strict median comparison yields a nonzero exit after writing the measurements and report. Check the report before interpreting the process status.

To separate timing from scoring, use these two commands in place of the sweep command. Use the same output directory for both stages.

```sh
python -I -B campaign4.py time --output fourth-separate
python -I -B campaign4.py score --output fourth-separate
```

## What the campaign measures

The [portable manifest](benchmark/campaign4.json) specifies the physics, solver settings, complete method inventory, 345 observations, model hashes and optional 30-pair schedules. Each observation runs in a fresh Python process with one numerical thread. The [timing worker](benchmark/fourth/run_holdout.py) uses the original fourth-case solver interfaces. Native compilation, model setup, scoring and file writes are outside the online timer. Each solver produces 105 synchronized, dense FP32 outputs through 5.2, including both transverse periods. The reduced output has 309,657,600 bytes. Each DG baseline writes its own physical mesh.

The online comparison uses median seconds. The fine DG reference for the fourth case has 768 × 192 cells. The coarse grids range from 96 × 24 to 736 × 184. Every DG control uses FP32 HLLC, SSPRK2 and CFL 0.50. Each reduced method uses the frozen 4 × 4 POD or hybrid autoencoder map. The 60- and 64-coordinate trials use the original nested restriction of the 68-coordinate checkpoint.

The [scorer](benchmark/fourth/score_holdout.py) checks repeat identity, the recorded stage evidence, admissibility, active learned maps, native diagnostics, retries and wave bounds before accepting a reduced point. It compares timed and diagnostic hashes and records exclusions and reasons. Only the fine trajectory is archived. Coarse and reduced states are scored in memory after checking their identity against timed outputs.

Errors are relative trapezoidal space–time L² percentages against the fourth-case fine DG trajectory. The [physical evaluator](benchmark/runs/rmi_dg_fine_20261225/score.py) covers vorticity, velocity, density, concentration, mixing-layer concentration and interface amplitude. Vorticity uses native velocity derivatives before overlap transfer. Mixing uses fine-reference concentrations in [0.05, 0.95]. Persistent-fold masks and terminal branch-cell comparisons are recorded separately.

## Read the decision

- `report/all_points.csv` contains every scored coarse or reduced row, including exclusion reasons. `report/measurements.csv` retains eligible rows. The `speedup` column uses this replay's fine median. The `development_speedup` column uses the fixed 8.245348957832903 s development baseline.
- `report/coverage.csv` compares each competitive coarse point with each reduced family for each error. The [strict evaluator](benchmark/fourth/strict_gate.py) first removes a coarse point only if another coarse point is at least as good in time and error and strictly better in one. A witness must have **both lower error and lower median time** than that coarse point. Ties fail. A separate column records the fastest witness whose slowest measured repeat is still faster than the fastest corresponding coarse repeat.
- `report/verified.json` reports completeness, exclusions, median coverage and repeat-range separation by family. A complete median pass requires one family to cover every competitive coarse point in all six metrics. Witnesses may vary by metric and grid within that family. No cross-family pooling is allowed. A median pass alone does not confirm a small or overlapping timing advantage.
- `rounds/` retains ordered timing receipts and first-round stage records. `scoring/cases/` retains individual scores, fold diagnostics and numerical checks.

## Optional paired timing

After scoring, select one of the IDs listed by `verify` to repeat its locked order against 96 × 24 DG. This is a separate timing-only comparison using the same frozen solver and requested outputs.

```sh
python -I -B campaign4.py pairs --output fourth-replay --case harmonic32-r68-autoencoder
```

The 30 pairs run in fresh processes. The endpoint report checks each physical hash against its earlier measurement. Confirmation requires a lower candidate median and a positive lower bound on the paired median difference, DG minus reduced. The endpoint report is separate from the primary median decision. Compiler, CPU and background workload can change numerical trajectories and timing order.

## Portable inputs

The fourth campaign was sealed before measurement. The manifest retains its original digest, seed, timing order, model identities, settings and all numerical source hashes. Installation-local provenance is excluded. One development-only timing receipt containing a machine-specific path is represented by its digest. It is unused by both solvers. The portable lock has its own digest. The launcher restores trailing whitespace in temporary source files before verifying the original native digests. Each build uses the original relative include tree. The local comparison code needs no personal skill directory or external gate program.
