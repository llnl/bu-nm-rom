# Bottom-up nonlinear manifold reduced order model with a shared decoder

> [!NOTE]
> This repository assumes familiarity with the formulation and terminology
> presented in the [accompanying paper](#related-paper). We recommend reading 
> the paper before exploring the code.
>
> Throughout this repository, `ddrom` is used as a lowercase form of DD-ROM.
> **DD** stands for *domain decomposition*, **NM** for *nonlinear manifold*,
> **LS** for *linear subspace*, and **ROM** for *reduced order model*.
> In our experiments, DD-NM-ROM uses an autoencoder (AE) to represent
> the nonlinear manifold, and DD-LS-ROM uses proper orthogonal decomposition
> (POD) to construct the linear subspace.

Large physical simulations can be expensive to run. This project learns a compact
representation of solutions on a small domain and reuses it to simulate larger
domains without retraining. This repository contains the paper's numerical experiments, 
comparing reduced models with full simulations in accuracy and runtime.

The standalone 1D diffusion tutorial introduces the local training and global
assembly workflow with a linear POD basis and explicit shared endpoint
coordinates. The paper develops a nonlinear shared decoder without interface
bases.

## Requirements and environment

The shared Python 3.11 environment below supports simulation, POD and
autoencoder (AE) training, visualization, and notebooks for the Burgers and
Navier–Stokes experiments.

| Purpose | Packages and tools |
| --- | --- |
| Numerical computation | `numpy`, `scipy>=1.12`, `numba`, `scikit-sparse<0.5`, `joblib`, `threadpoolctl` |
| Model training | `torch`, `scikit-learn` |
| Visualization and result analysis | `matplotlib`, `cmasher`, `pandas`, `jupyterlab` |
| External libraries and tools | SuiteSparse/CHOLMOD, FFmpeg |

Python standard-library modules and automatically installed dependencies are not
listed separately.

### Create one shared environment

With Conda installed, run the following from the top-level repository directory.
Conda installs SuiteSparse/CHOLMOD and FFmpeg into the same environment as the
Python packages.

```bash
conda create -n bottom-up-rom -c conda-forge \
  python=3.11 pip \
  numpy "scipy>=1.12" numba matplotlib \
  cmasher joblib threadpoolctl "scikit-sparse<0.5" \
  scikit-learn jupyterlab pandas \
  suitesparse ffmpeg

conda activate bottom-up-rom

python -m pip install torch
```

Keep this environment active when working in either 2D experiment folder.

The SciPy and scikit-sparse version constraints match the solver APIs used by
this repository.

## Repository layout and where to start

```text
<repository>/
├── README.md
├── ddrom-burgers/     # 2D viscous Burgers experiments
│   └── README.md      # Data generation, training, simulation, and comparison
├── ddrom-erf/         # Tracer, vortex and density-current examples
├── ddrom-lattice/     # 3D solid lattice compression with shared interface POD
├── ddrom-ns/          # 2D incompressible Navier–Stokes experiments
│   └── README.md      # Data generation, training, benchmarks, and comparison
└── ddrom-diffusion/   # Standalone linear 1D diffusion tutorial
    └── README.md      # Independent setup, verification, and visualization
```

**Burgers:** Follow [ddrom-burgers/README.md](ddrom-burgers/README.md) for the
2D viscous Burgers experiments, including both POD and AE reduced models.

**Navier–Stokes:** Follow [ddrom-ns/README.md](ddrom-ns/README.md) for the
2D incompressible Navier–Stokes experiments, including POD or AE training
and benchmark comparisons.

Run the 2D guides' commands **inside their respective experiment folders**.
In those guides, “repository root” means `ddrom-burgers/` or `ddrom-ns/`.
After preparing the shared environment above, continue with data generation in
the relevant guide.

Datasets, trained models, and simulation results are generated locally using
those instructions; they are not included in this distribution. The guides also
explain how to point the simulation configurations to your generated model files.

Follow the [diffusion guide](ddrom-diffusion/README.md) for a smaller Python
environment and a worked example that generates its training data and results
locally. [View the solution animations](ddrom-diffusion/README.md#solution-animations).

### Additional ERF examples

The [ERF examples](ddrom-erf/README.md) demonstrate shared local POD bases
for tracer transport, isentropic vortices and a Boussinesq density current. They include
portable regression checks and native benchmarks for macOS and Linux.
Follow the [reproduction guide](ddrom-erf/README.md#reproduce-the-published-results)
to regenerate the videos, benchmark tables and scaling plot.

![Four sharp and four smooth vortices move across the grid. The rank map tracks patches with 3, 64 or 160 modes.](ddrom-erf/vortex/results/ERF-DD-FEM-Vortex-Mixed.gif)

The right panel shows how each patch changes its local basis as vortices
move.

![Two density currents on 12.8 km training domains and a DD-FEM prediction on a 25.6 km domain. Insets show the 64-cell and 16-point sampling patterns.](ddrom-erf/density_current/results/Density-Current-Hyper-Grids.gif)

The density current spreads across a domain twice the width of each training
run. The solver evaluates all 64 cells near the front and samples 16 in
quieter patches. [See the density-current results](ddrom-erf/density_current/results/README.md).

![The cold current stops short of the right wall during training. In the 25.6 km test, the current hits the wall and rises 5.125 km.](ddrom-erf/density_current/results/wall/optimized/Wall-impact.gif)

The same 48 modes per field predict a wall impact absent from both training runs.
[Compare accuracy and timings on two domain widths](ddrom-erf/density_current/WALL.md).

[Watch all animated examples](ddrom-erf/README.md#animated-previews).

### 3D lattice compression

The [linear lattice example](ddrom-lattice/README.md) trains a shared
interface basis on eight cells and reuses it on specimens with up to
1,000 cells. Compare full FEM, exact static condensation and DD-FEM
for uniform and off-center loading. The [mesh refinement study](ddrom-lattice/linear/results/refinement/README.md)
separates discretization error from reduction error.

[![Off-center compression of a 1,000-cell lattice, with deformation magnified 100 times](ddrom-lattice/linear/results/compression.png)](ddrom-lattice/linear/results/compression.mp4)

The [nonlinear lattice example](ddrom-lattice/nonlinear/README.md) uses
neo-Hookean elasticity and a shared 178-point quadrature rule. On a
1,000-cell specimen, DD-FEM ran **4.31× faster** than optimized full FEM
with **0.146%** final displacement error. See the
[matched solver benchmark](ddrom-lattice/nonlinear/results/hyper/eqp/jacobian/global/matched/README.md)
for timings, the shifted load test and reproduction commands.

The [connected-lattice self-contact example](ddrom-lattice/contact/self_contact/README.md)
compresses and unloads 1,000 bowed struts joined by solid plates. With the
same reflection symmetry in both solvers, DD-FEM ran **25.25× faster** than
full FEM with **0.00732%** global displacement error at peak compression.

The [8 × 8 woodpile example](ddrom-lattice/contact/woodpile/README.md)
trains 3D weld and filament bases on 2 × 2, 4 × 4 and 6 × 6 specimens.
Across three new comparisons, adaptive DD-FEM was **about 4× faster online**
with **about 1.25% relative load-curve error** through 50% compression.
The [sequential rerun](ddrom-lattice/contact/woodpile/results/validation/README.md)
measured **4.15×** and **1.24%**. [Watch the full-size movie](ddrom-lattice/contact/woodpile/results/validation/serial/woodpile.mp4).

[![Training on three small woodpiles and comparing six-layer compression with full FEM](ddrom-lattice/contact/woodpile/results/validation/serial/results.png)](ddrom-lattice/contact/woodpile/results/validation/serial/woodpile.mp4)

The [multicore 8 × 8 benchmark on Dane](ddrom-lattice/contact/woodpile/results/dane/README.md)
compares 1–32 cores and measures **8.14× online speed-up** at 32 cores through
50% compression with **1.27% load-curve error**.
[Reproduce the runs and plots](ddrom-lattice/contact/woodpile/DANE.md).

The [16 × 16 woodpile benchmark](ddrom-lattice/contact/woodpile/ADAPTIVE16.md)
uses the same local training data on 1,179,648 bricks. Adaptive DD-FEM
reached **7.03× speed-up and 1.70% load-curve error** in the original run.
A fresh run measured **4.34× and 2.95%** against the same full FEM reference.
[Watch all six layers during compression](ddrom-lattice/contact/woodpile/results/adaptive16/compression.gif).

## Tests

Run the unit and numerical regression suite from the repository root.

```bash
conda env create --file tests/environment.yml
conda activate bu-nm-rom-tests
python -m pytest
```

`python -m pytest -m regression` runs the small solver and workflow cases.
`python -m pytest -m 'not regression'` runs the unit checks. GitHub Actions
runs both on pull requests and on pushes to `main`.

The ERF tests check tracer and vortex trajectories against independent references, compile the native kernels, and compare a short density-current solve with a separately computed reference. On Linux, install a C++17 compiler with OpenMP and OpenBLAS development headers and libraries before running pytest.

Lattice tests cover linear transfer, two nonlinear loads, full and reduced strut-contact cycles, and woodpile force and tangent projection.

The suite checks Burgers residuals and Jacobians, the shared nonlinear decoder
and its reduced assembly, periodic Navier–Stokes partitioning and time stepping,
and convergence and reconstruction in the 1D diffusion example. The cases
generate their own inputs. Comparisons use analytic or discrete references,
finite differences, and numerical tolerances.

## Related paper

[Compatible by Construction: Bottom-Up Nonlinear Model Reduction without Interface Bases](https://arxiv.org/abs/2611.17773)

Youngkyu Kim and Youngsoo Choi · arXiv preprint, 2026

If you use this work in your research, please consider citing the paper.

```bibtex
@misc{kim2026compatibleconstructionbottomupnonlinear,
  title={Compatible by Construction: Bottom-Up Nonlinear Model Reduction without Interface Bases},
  author={Youngkyu Kim and Youngsoo Choi},
  year={2026},
  eprint={2611.17773},
  archivePrefix={arXiv},
  primaryClass={math.NA},
  url={https://arxiv.org/abs/2611.17773},
}
```

## Release

### Software

- Version: 1.0.0
- LLNL release number: LLNL-CODE-2027198

This software is distributed under the terms of the MIT license. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

### Manual

IM release number: LLNL-SM-2024568
