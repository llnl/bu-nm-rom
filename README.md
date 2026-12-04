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

## Requirements and environment

The shared Python 3.11 environment below includes all packages needed for
simulation, POD and autoencoder (AE) training, visualization, and notebook
execution in both experiments.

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

Keep this environment active when working in either experiment folder.

The SciPy and scikit-sparse version constraints match the solver APIs used by
this repository.

## Repository layout and where to start

```text
<repository>/
├── README.md
├── ddrom-burgers/     # 2D viscous Burgers experiments
│   └── README.md      # Data generation, training, simulation, and comparison
├── ddrom-erf/         # Tracer, vortex and density-current examples
└── ddrom-ns/          # 2D incompressible Navier–Stokes experiments
    └── README.md      # Data generation, training, benchmarks, and comparison
```

**Burgers:** Follow [ddrom-burgers/README.md](ddrom-burgers/README.md) for the
2D viscous Burgers experiments, including both POD and AE reduced models.

**Navier–Stokes:** Follow [ddrom-ns/README.md](ddrom-ns/README.md) for the
2D incompressible Navier–Stokes experiments, including POD or AE training
and benchmark comparisons.

Run each guide's commands **inside its own experiment folder**, not from this
top-level directory. In those guides, “repository root” means `ddrom-burgers/`
or `ddrom-ns/`, respectively. After preparing the shared environment above,
continue with data generation in the relevant guide.

Datasets, trained models, and simulation results are generated locally using
those instructions; they are not included in this distribution. The guides also
explain how to point the simulation configurations to your generated model files.

### Additional ERF examples

The [ERF examples](ddrom-erf/README.md) demonstrate shared local POD bases
for tracer transport, isentropic vortices and a Boussinesq density current. They include
portable regression checks and optional accelerated macOS benchmarks.
Follow the [reproduction guide](ddrom-erf/README.md#reproduce-the-published-results)
to regenerate the videos, benchmark tables and scaling plot.

[![Four sharp and four smooth vortices move across the grid. The rank map tracks patches with 3, 64 or 160 modes.](ddrom-erf/vortex/results/ERF-DD-FEM-Vortex-Mixed.gif)](ddrom-erf/vortex/results/ERF-DD-FEM-Vortex-Mixed.mp4)

The right panel shows how each patch changes its local basis as vortices
move.

[![Two density currents on 12.8 km training domains and a DD-FEM prediction on a 25.6 km domain. Insets show the 64-cell and 16-point sampling patterns.](ddrom-erf/density_current/results/Density-Current-Hyper-Grids.gif)](ddrom-erf/density_current/results/Density-Current-Hyper-Grids.mp4)

The density current spreads across a domain twice the width of each training
run. The solver evaluates all 64 cells near the front and samples 16 in
quieter patches. [See the density-current results](ddrom-erf/density_current/results/README.md).

[![The cold current stops short of the right wall during training. In the 25.6 km test, the current hits the wall and rises 5.125 km.](ddrom-erf/density_current/results/wall/optimized/Wall-impact.gif)](ddrom-erf/density_current/results/wall/optimized/Wall-impact.mp4)

The same 48 modes per field predict a wall impact absent from both training runs.
[Compare accuracy and timings on two domain widths](ddrom-erf/density_current/WALL.md).

[Watch all animated examples](ddrom-erf/README.md#animated-previews).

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
