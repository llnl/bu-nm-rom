# 2D Burgers: FOM and DD-ROM

Generate FOM simulation data, train both POD and autoencoder (AE) models,
then compare their DD-ROM results with a FOM test case.

**Workflow:** environment → FOM training data → POD training → AE training →
FOM test case → both DD-ROM runs → comparison and plots.

The steps below start with the source files and configurations in the repository.
They generate the datasets, trained models, and simulation outputs as you go.
Run all commands from the repository root, where `run_fom.py` is located.

## From local training to the global solve

```mermaid
flowchart LR
    A["3 × 3 periodic tiles<br/>Vary initial velocity profiles<br/>Fit shared u and v POD bases or decoders<br/>from 50 × 50 cell snapshots"]
    B["15 × 15 tiles<br/>Give each tile its own coordinates<br/>Decode neighboring face values for<br/>convective and diffusive fluxes"]
    C["At each time step, minimize the<br/>coupled velocity residual by Gauss–Newton<br/>Decode and join the 225 velocity tiles"]
    A --> B --> C
```

![Local training velocity, one retained spatial mode and reconstructed velocity in a larger periodic Burgers solve](media/pod-transfer.png)

The [small POD illustration](plot_pod_transfer.py) uses the same finite-volume and DD-ROM solvers with a coarser tile mesh. The 15 × 15 benchmark configuration uses 50 × 50 cells per tile.

## 1. Prepare the environment

Use Python 3.10 or newer. Create an environment, or install these dependencies
in your existing environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "numpy>=1.26" "scipy>=1.11" "numba>=0.60" \
  torch matplotlib jupyterlab
```

The scripts load `src/` directly; package installation is unnecessary.

## 2. Generate FOM training data

Create the case configurations from [configs/datasets/burgers_v2.json](configs/datasets/burgers_v2.json):

```bash
python generate_fom_dataset_configs.py configs/datasets/burgers_v2.json
```

The default dataset contains 1,600 training, 400 validation, and 200 test cases
under `datasets/burgers_v2/`. This command generates `manifest.json` and each
case's `config.json`. Compute the FOM trajectories next:

```bash
for config in datasets/burgers_v2/{train,validation,test}/case_*/config.json; do
  python run_fom.py "$config" || break
done
```

Each case directory receives `solution.npz` and `summary.json`.
Check that all cases have `status: completed` before training; if a run fails,
inspect its `summary.json` and resolve the failure first.

For a quick test before generating the full dataset, use
[configs/datasets/burgers_small_v1.json](configs/datasets/burgers_small_v1.json)
instead. It contains only six cases: two each for training, validation, and test.

```bash
python generate_fom_dataset_configs.py configs/datasets/burgers_small_v1.json
for config in datasets/burgers_small_v1/{train,validation,test}/case_*/config.json; do
  python run_fom.py "$config" || break
done
```

To test POD and AE training on this dataset, change the commands in steps 3–4
to use `--results_root datasets/burgers_small_v1` and
`--model_root basis/models_small_v1` to keep these models separate.
The small dataset uses 25×25 cells per subdomain; its models cannot be used
with the 50×50 subdomains in the 15×15 benchmark below. Use `burgers_v2.json`
for the full workflow in steps 3–7.

## 3. Train POD

Train rank-49 bases for both velocity components using the training split:

```bash
python basis/train/train_pod.py \
  --results_root datasets/burgers_v2 \
  --fields u v --r_fixed 49 \
  --model_root basis/models --tag pod --save_eval
```

The generated files are:

```text
basis/models/nsub_03x03/pod/pod_u_r49.pkl
basis/models/nsub_03x03/pod/pod_v_r49.pkl
basis/models/nsub_03x03/pod/eval_pod_latest.json
```

The evaluation JSON reports reconstruction errors on the training and test splits.

## 4. Train AE

Train the AE models for both components with a kNN decoder mask:
`b=10`, `db=1`, and `k=5`.

```bash
python basis/train/train_ae.py \
  --results_root datasets/burgers_v2 --fields u v \
  --latent_size 20 --en_hidden_sizes 300 200 100 \
  --en_layer_type dense --de_layer_type prune \
  --activation silu --bias false \
  --mask_type knn --mask_b 10 --mask_db 1 --mask_k 5 \
  --norm_mode none --norm_kind none \
  --batch_size 918 --lr 0.0005 --num_epochs 10000 \
  --model_root basis/models --tag ae \
  --verify_export --save_summary --plot_history
```

Training uses the `train` split, selects the best model using `validation`,
and evaluates it on `test`. The device is selected automatically;
use `--device cpu`, `--device cuda`, or `--device mps` to choose explicitly.

Results are saved in `basis/models/nsub_03x03/ae/`:

- `ae_u_*_AE_scaled.pkl` and `ae_v_*_AE_scaled.pkl`: exported DD-ROM models.
- `train_summary_*.json`: training settings, errors, and exported filenames.
- `*_history.png`: training and validation loss curves.

The terminal prints the actual exported filenames. Keep them for step 6.
The `*` above denotes the settings and run identifier included in each filename.

## 5. Generate the FOM test case

Create the larger test configurations:

```bash
python generate_fom_dataset_configs.py configs/datasets/burgers_15x15_v2.json
```

This creates ten cases under `datasets/burgers_15x15_v2/test/`.
The remaining steps use test case `000000`:

```bash
python run_fom.py datasets/burgers_15x15_v2/test/case_000000/config.json
```

Its FOM reference files are `solution.npz` and `summary.json` in that case
directory. The comparison commands in step 7 read these files as the FOM
reference when evaluating the POD and AE DD-ROM results.

## 6. Connect the trained models and run DD-ROM

Select the two benchmark configurations in the same terminal:

```bash
benchmark_root=configs/benchmarks/burgers_15x15_v2
pod_model=pod_u_r49_v_r49
ae_model=ae_u_z20_v_z20_h300-200-100_maskknn_b10_db1
pod_config="$benchmark_root/$pod_model/case_000000/ddrom.json"
ae_config="$benchmark_root/$ae_model/case_000000/ddrom.json"
```

Open the two `ddrom.json` files and update their `manifold` paths to the models
produced in steps 3 and 4. The paths shipped in these configurations refer to
previous training runs and must be replaced.

In the POD configuration (`$pod_config`), replace the `manifold` object with:

```json
{
  "kind": "pod",
  "u_artifact": "../../../../../basis/models/nsub_03x03/pod/pod_u_r49.pkl",
  "v_artifact": "../../../../../basis/models/nsub_03x03/pod/pod_v_r49.pkl"
}
```

In the AE configuration (`$ae_config`), keep `manifold.kind` as `ae`.
Set `manifold.u_artifact` and `manifold.v_artifact` to the respective exported
filenames from step 4, each prefixed with
`../../../../../basis/models/nsub_03x03/ae/`. List the files with:

```bash
ls basis/models/nsub_03x03/ae/*_AE_scaled.pkl
```

Paths inside JSON files are relative to the JSON's directory; absolute paths
also work. Keep the benchmark's other settings, including `output`, as supplied.
Run both models after saving the updated configurations:

```bash
python run_ddrom.py "$pod_config"
python run_ddrom.py "$ae_config"
```

Each run writes `solution.npz` and `summary.json` under
`outputs/benchmarks/burgers_15x15_v2/<model>/case_000000/ddrom/`,
where `<model>` is the corresponding `pod_model` or `ae_model` above.
Both summaries must report `status: completed` before comparison.

## 7. Compare and visualize

Run the matching comparison commands in the same terminal:

```bash
python compare_fom_ddrom.py "$benchmark_root/$pod_model/case_000000/compare_fom_ddrom.json"
python compare_fom_ddrom.py "$benchmark_root/$ae_model/case_000000/compare_fom_ddrom.json"
```

Each comparison writes `comparison.npz` and `summary.json` next to its DD-ROM
result directory, in `case_000000/comparison/`. Read the summary for errors
and FOM/DD-ROM timing ratios.

Open the plotting notebook:

```bash
jupyter lab notebooks/compare_fom_ddrom_results.ipynb
```

In its **FOM and DD-ROM inputs** cell, replace the input settings with:

```python
FOM_ROOT = ROOT / "datasets" / "burgers_15x15_v2" / "test" / "case_000000"
BENCHMARK_ROOT = ROOT / "outputs" / "benchmarks" / "burgers_15x15_v2"
DDROM_ROOT = None
DDROM_MODEL_LABELS = None
DDROM_INPUTS = {
    "POD": BENCHMARK_ROOT / "pod_u_r49_v_r49" / "case_000000",
    "AE": BENCHMARK_ROOT / "ae_u_z20_v_z20_h300-200-100_maskknn_b10_db1" / "case_000000",
}
OUTPUT_TAG = "pod_ae_comparison"
```

Run all cells. Figures and metrics appear under
`notebooks/outputs/compare_fom_ddrom_results/pod_ae_comparison/`.
The notebook reads the original FOM and DD-ROM results directly.

To make a FOM animation, install the `ffmpeg` executable on `PATH`, then run:

```bash
python make_animations.py datasets/burgers_15x15_v2/test/case_000000
```

For another test case, repeat steps 5–7 with its case directory and update
both model paths in that case's DD-ROM configurations. Additional training
options are available through each trainer's `--help`.

## IM release number
LLNL-SM-2024568