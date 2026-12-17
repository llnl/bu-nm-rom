# 2D incompressible Navier–Stokes FOM and DD-ROM

## Overview

This repository provides a full-order model (FOM) and a domain-decomposed
reduced-order model (DD-ROM) for two-dimensional incompressible Navier–Stokes
flow. The workflow covers FOM data generation, offline POD or autoencoder (AE)
training, online DD-ROM execution, and comparison against the FOM.

This guide uses the scripts included in the public distribution. Run all
commands from the repository root. Datasets and trained models are generated
locally and are not included in the public distribution.

## From local training to the global solve

```mermaid
flowchart LR
    A["3 × 3 periodic tiles<br/>Vary the forcing angles<br/>Pool tile snapshots of u, v and p<br/>Fit a POD basis or decoder for each field"]
    B["15 × 15 tiles<br/>Each tile owns three sets of coordinates<br/>Decode neighbor stencil values for<br/>momentum and incompressibility"]
    C["Gauss–Newton updates the coupled<br/>coordinates with a mean-pressure penalty<br/>Decode velocity and pressure on all tiles"]
    A --> B --> C
```

![Local velocity snapshot, POD mode and reconstructed velocity in a larger periodic shear-flow test](media/pod-transfer.png)

The [small POD illustration](plot_pod_transfer.py) uses a periodic shear forcing. The benchmark uses spatially varying forcing angles and also trains on pressure.

## Requirements

Use a Python environment with:

- NumPy, SciPy, Matplotlib, and cmasher;
- joblib, threadpoolctl, and scikit-sparse with SuiteSparse/CHOLMOD for DD-ROM;
- PyTorch and scikit-learn for AE training.

FFmpeg is also required by the animations enabled in the simulation scripts.
Use each command's `--help` for its available options.

## Canonical execution

### 1. Generate input parameters

Run `bench/make_angles_sobol.py` to create forcing-angle arrays. This example
uses a 3×3 decomposition with eight training cases and two test cases, using
separate Sobol index ranges.

```bash
python bench/make_angles_sobol.py \
  --nsub-x 3 --nsub-y 3 --num-cases 8 --start-index-base 0 \
  --out bench/cases/angles_train_03x03.npy

python bench/make_angles_sobol.py \
  --nsub-x 3 --nsub-y 3 --num-cases 2 --start-index-base 8 \
  --out bench/cases/angles_test_03x03.npy
```

### 2. Generate FOM datasets

Run `fom/run_NS_fom_parallel.py` for each split. Input arrays must already
exist; `--case_end` is exclusive.

```bash
python fom/run_NS_fom_parallel.py \
  --split train --angles_path bench/cases/angles_train_03x03.npy \
  --results_root results_3x3 --case_start 0 --case_end 8 \
  --nsub_x 3 --nsub_y 3 --max_workers 1 --save_every 1

python fom/run_NS_fom_parallel.py \
  --split test --angles_path bench/cases/angles_test_03x03.npy \
  --results_root results_3x3 --case_start 0 --case_end 2 \
  --nsub_x 3 --nsub_y 3 --max_workers 1 --save_every 1
```

Grid, time-stepping, and physical settings are defined inside the runners.
Keep these settings consistent with the benchmark runners when changing them.

## DD-ROM workflow

### 3. Train POD or AE models

Run `ddrom/train/train_pod.py` to train a separate POD model for each of
`u`, `v`, and `p`:

```bash
python ddrom/train/train_pod.py \
  --results_root results_3x3 --fields u v p --r_fixed 5 --save_eval
```

The models are saved as `ddrom/models/nsub_03x03/pod/pod_{u,v,p}_r5.pkl`.
For AE training, use `ddrom/train/train_ae.py`:

```bash
python ddrom/train/train_ae.py \
  --results_root results_3x3 --fields u v p \
  --latent_size 5 --num_epochs 100 --save_summary
```

AE models are saved under `ddrom/models/nsub_03x03/ae/`; use the exported
`*_AE_scaled.pkl` files for online execution. Case counts, POD rank, and AE
training settings above are examples to adjust for the experiment.

### 4. Run FOM and DD-ROM benchmarks

Run `bench/run_NS_fom_bench.py` and `bench/run_NS_ddrom_bench.py` with the
same test inputs and output root. The DD-ROM command below uses the POD models
generated in step 3.

For larger problems, such as a 15×15 decomposition, use iterative solvers:
`--solver gmres` for FOM and `--solver pcg` for DD-ROM, as shown in
[`bench/run_bench_15x15.sh`](bench/run_bench_15x15.sh).

```bash
python bench/run_NS_fom_bench.py \
  --nsub_x 3 --nsub_y 3 --solver direct \
  --angles_path bench/cases/angles_test_03x03.npy --out_root bench/results

python bench/run_NS_ddrom_bench.py \
  --nsub_x 3 --nsub_y 3 --solver sparse \
  --angles_path bench/cases/angles_test_03x03.npy --out_root bench/results \
  --u_model ddrom/models/nsub_03x03/pod/pod_u_r5.pkl \
  --v_model ddrom/models/nsub_03x03/pod/pod_v_r5.pkl \
  --p_model ddrom/models/nsub_03x03/pod/pod_p_r5.pkl
```

To evaluate an AE, replace the three model paths with the corresponding
exported AE files.

## FOM--DD-ROM comparison

### 5. Compare accuracy and execution time

Run `bench/pareto_eval.py` after both benchmarks finish:

```bash
python bench/pareto_eval.py \
  --root_nsub_xXnsub_y bench/results/03x03 --plot_time_errors
```

This writes error metrics, FOM/DD-ROM simulation-time ratios, and Pareto and
time-error plots under `bench/results/03x03/eval/`. Timing ratios cover the
saved simulation timings; offline training is excluded.

## Output

| Output | Location for the examples above |
|---|---|
| FOM training and test cases | `results_3x3/{train,test}/case_XXXXXX/` |
| Trained POD and AE models | `ddrom/models/nsub_03x03/{pod,ae}/` |
| FOM benchmark cases | `bench/results/03x03/fom/test/case_XXXXXX/` |
| DD-ROM benchmark cases | `bench/results/03x03/ddrom/<model_tag>/test/case_XXXXXX/` |
| Comparison metrics and plots | `bench/results/03x03/eval/` |

Simulation case directories contain `snapshots.npz` and `summary.json`.
The DD-ROM benchmark derives `<model_tag>` from the model filenames.

## IM release number
LLNL-SM-2024568