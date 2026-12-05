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
├── ddrom-biology/     # Standalone DD-FEM applications
│   ├── plant-tissue/  # Pressurized elastic sheet and hyper-reduction
│   ├── lobed-leaf/    # Adaptive sampling on a five-lobed sheet
│   └── elastic-rod/   # DNA-inspired bending, twisting and self-contact
├── ddrom-burgers/     # 2D viscous Burgers experiments
│   └── README.md      # Data generation, training, simulation, and comparison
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

## Biology applications

The [biology examples](ddrom-biology/README.md) have their own setup and
include videos, measured timings and reproduction instructions. Start with
[plant tissue mechanics](ddrom-biology/plant-tissue/README.md) to see a
local POD basis transfer from 9 to 900 cells in a synthetic bending test.
The [five-lobed leaf](ddrom-biology/lobed-leaf/README.md) extends this approach
to 3,408 cells with spatially varying quadrature and a coupled interface solve.
The [DNA-inspired elastic rod](ddrom-biology/elastic-rod/README.md) reuses
12 local modes for a four-turn helix and a [16-turn rod with self-contact](ddrom-biology/elastic-rod/contact/README.md).

The [adaptive supercoiling example](ddrom-biology/elastic-rod/supercoil/multi/README.md)
switches between six and twelve modes as two contact regions form and merge.
See the [performance report](ddrom-biology/elastic-rod/supercoil/multi/SPEED.md)
and [reproduction steps](ddrom-biology/elastic-rod/supercoil/multi/README.md#reproduce-the-adaptive-benchmark).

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
