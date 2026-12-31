# Passive tracer transport with local linear bases

**Mixed-patch joint LSPG beat every coarse-grid Pareto point through 10% error on three transport problems.** It covered 12, 14 and 8 coarse controls for each of two references. All 68 selected comparisons also passed an independent timing check. Configurations vary along the fronts.

The [separate comparison with the existing LLNL solver](upstream/README.md) tells us when to use each method. On one plume, the original NumPy algorithm skips exactly empty height bands and wins at both 1% and 10% error. On eight plumes, joint LSPG led the tested reduced solvers at 10% for both durations and at 1% for 80 steps. None of the tested 800-step configurations met both 1% targets.

![Local donor fields and POD modes, mixed patch assembly and the 800-step reference, rank-25 prediction and absolute error](results/transport.gif)

## From local training to a larger solve

Prescribed horizontal wind varies with height. It carries a passive scalar around a periodic domain without vertical transport. The PDE, upwind stencil and three-stage Runge–Kutta update are **linear**. We use linear trial spaces throughout. Each native cell is 0.125 m wide. The one-plume domain spans 8 m on a side and the eight-plume domain spans 32 m.

[Local training](training.py) uses twelve independent 6 m square periodic simulations. Three additional donors supply [validation errors](results/training/validation.csv). We reserve a constant mode to preserve each patch mean and fit orthonormal POD modes to the fluctuations. Prescribed tensor Legendre modes provide a second linear basis. See the [seeds, sampling schedule and basis hashes](results/training/audit.json). The global test trajectories never enter training. These are known development workloads and informed the design sweep.

![Local patches of side 4, 8 and 16 cells, the uniform and mixed tilings and periodic coupling](results/patches.png)

Wind changes most sharply near the ground. We place smaller patches in the bottom 4 m and larger patches above. Within each band, periodic neighbors supply the same cell values to both sides of a shared face. There is no flux across the horizontal split. The animation uses 512 lower 4 × 4 patches at rank 12 and 896 upper 8 × 8 patches at rank 25. The global system advances 28,544 coefficients. It returns all 65,536 cells at each of 201 saved times. The GIF displays every fifth saved frame.

We adapt [Kim and Choi’s joint least-squares Petrov–Galerkin formulation](https://arxiv.org/abs/2611.17773) to a linear transport equation. Each cell has one owner. The coupled least-squares update minimizes the residual of the assembled native time step over all patch coordinates. The orthonormal, disjoint local bases reduce this minimization to a projection of the complete target.

### What the optimized solver computes

[Assembly](assembly.py) forms the first three powers of the horizontal stencil before local projection. This projects the full discrete RK3 target, including a second upstream patch for four-cell elements. Periodic Fourier phases combine the local blocks. Powers of the same time map connect outputs at the prescribed times.

[Direct reconstruction](solver.py) places reduced histories in output order and decodes them in batches. The rank-25 long run uses this exact path. A separate bounded path omits only sufficiently small mean-free output fluctuations. The reduced state and time evolution are unchanged. Orthonormality and disjoint patches bound the per-frame change relative to the initial field norm. The `budget` column distinguishes exact variants, fixed 10⁻⁶ tolerance and tolerances derived from local validation. Each accelerated configuration is checked against its own unmodified parent.

## What the timings measure

| Case and control | Upper rank | Parent | Optimized | Coarse | Native error, optimized vs coarse |
|---|---:|---:|---:|---:|---:|
| Single, 80 steps, 63² cubic | 32 | 3.05 ms | 2.62 ms | 2.98 ms | 0.02756% vs 0.03154% |
| Eight, 80 steps, 112² linear | 13 | 16.18 ms | 12.39 ms | 16.96 ms | 1.8235% vs 2.2300% |
| Eight, 80 steps, 255² cubic | 36 | 74.46 ms | 47.75 ms | 55.54 ms | 0.009321% vs 0.009442% |
| Eight, 800 steps, 255² cubic | 25 | 112.15 ms | 91.96 ms | 137.17 ms | 0.07954% vs 0.09317% |

These are representative primary medians. The 112² row uses 8 × 8 rank 6 below and 16 × 16 above. Other rows use 4 × 4 rank 12 below and 8 × 8 above. Each parent has the same sizes and ranks as its optimized child.

**Limits.** The 63² comparison was close, with 18 wins in 31 repeat pairs and medians of 3.246 vs 3.332 ms. Including setup, rank 36 takes 100.34 ms versus 57.36 ms for 255² in the short eight-plume case. Long-run rank 25 takes 125.83 ms including setup versus 138.77 ms for 255². Its online time exceeds the fine Fourier solver's 75.92 ms. The fastest configuration meeting the 10% target uses lower ranks.

The reference solver uses the native sparse RK3 update. The fine timing baseline applies the same update by Fourier modes. The [refinement study](results/refinement/README.md) compares both against exact periodic translation. The native physical error grows to 1.886% over 800 steps. This explains why a small error relative to native RK3 can coexist with a much larger physical error.

We measured FP64 online time on macOS ARM64 with one numerical thread, OpenBLAS, SciPy FFT and Numba. Two warmups precede nine shuffled paired rounds per case. Time includes projection, advancement, output allocation, reconstruction and any coarse transfer. Initial field generation, training, assembly, JIT compilation, scoring and disk I/O are separate. Short runs return all 81 fields. Long runs return 201 fields at stride four. Coarse controls vary mesh, stable step size and interpolation order. No reference solver was changed to favor a reduced method.

## Measured Pareto fronts

Each error pools squared differences over every output cell and time, divides by the corresponding reference sum of squares and takes the square root. CSV errors are fractions. Each panel filters **unrounded error ≤ 10%** independently before computing nondominated points. Panel counts report exclusions. The raw tables retain out-of-range measurements. Speedup divides the fine Fourier median by the online median for the same workload. Higher and farther left is better.

A single family must have a strictly faster, more accurate configuration for every eligible coarse frontier point on both references. The separate confirmation keeps each primary choice fixed. It requires a lower median and at least 16 wins in 31 new pairs. The initial short study had a miss at 112² and a failed repeat at 63². The reported follow-up retained those designs, added intermediate ranks and reran both short campaigns. The 800-step study retains its original timings. No times are pooled across campaigns.

The tables retain every joint LSPG, coarse and fine row from the measured campaigns, including all failures. The raw positions keep the original order, with gaps where other methods ran. The replay times only the methods here. The [original tracer results](../results/README.md) use a different timing baseline and output schedule.

![Primary and independent time ratios for the mixed joint LSPG selections across both references](results/coverage.png)

### One plume on 64² for 80 steps

![One plume on 64² for 80 steps, speedup versus error against native RK3 and exact transport](results/single/fronts.png)

[All configurations](results/single/points.csv) · [Front membership](results/single/fronts.csv) · [Paired checks](results/single/review.csv)

### Eight plumes on 256² for 80 steps

![Eight plumes on 256² for 80 steps, speedup versus error against native RK3 and exact transport](results/eight/fronts.png)

[All configurations](results/eight/points.csv) · [Front membership](results/eight/fronts.csv) · [Paired checks](results/eight/review.csv)

### Eight plumes on 256² for 800 steps

![Eight plumes on 256² for 800 steps, speedup versus error against native RK3 and exact transport](results/long/fronts.png)

[All configurations](results/long/points.csv) · [Front membership](results/long/fronts.csv) · [Paired checks](results/long/review.csv)

The `points.csv` tables contain the configuration, errors, setup time, all nine online trials, medians and speedups. Each case also contains the measured order in `timings.csv`, the software environment in `campaign.json` and the additional raw rounds in `confirmation/timings.csv`. The [audit](audit.py) checks the reported times and recomputes the mixed and combined joint POD comparisons independently of hardware speed.

## Reproduce

Use the [shared Python 3.11 environment](../../../README.md#create-one-shared-environment) with NumPy, SciPy, Numba, threadpoolctl, Matplotlib, Pillow and pytest. From the repository root, run the full-order tests before interpreting reduced results. They compare independent ERF data, the native operator, the individual RK stages, restarts and complete trajectories. The single-plume native final field agrees with ERF to 2.2 × 10⁻¹⁵ relative error.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -B -m pytest -q tests/test_erf_joint_lspg.py tests/test_erf_joint_evidence.py
cd ddrom-erf/tracer
python -B -m joint_lspg.audit
python -B -m joint_lspg train --output /tmp/tracer-training
python -B -m joint_lspg long --id lspg-pod-b4-r12-top8-r25-direct
for case in single eight long; do
    python -B -m joint_lspg "$case" --all --verify
    python -B -m joint_lspg "$case" --all --output "/tmp/joint-$case.csv"
done
python -B -m joint_lspg.patches
python -B -m joint_lspg.plot
python -B -m joint_lspg.animate
```

A complete sweep can take several minutes and retain many assembled operators. Use fresh output paths. Retraining can change eigenvector signs or orientations across BLAS implementations. The measured replay uses the checked-in bases. The [matched LLNL benchmark](upstream/README.md#reproduce) has separate commands and raw timings.
