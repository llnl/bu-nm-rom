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
├── ddrom-biology/     # Vascular, lung, cardiac, plant-tissue, leaf and rod examples
├── ddrom-burgers/     # 2D viscous Burgers experiments
│   └── README.md      # Data generation, training, simulation, and comparison
├── ddrom-hydrodynamics/ # Euler shocks, Kelvin–Helmholtz and Rayleigh–Taylor flow
├── ddrom-erf/         # Tracer, vortex and density-current examples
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

The example guides explain how to generate datasets, train models, reproduce
simulations, and select model files. Some standalone examples include small
frozen checkpoints and measured results for direct replay.

Follow the [diffusion guide](ddrom-diffusion/README.md) for a smaller Python
environment and a worked example that generates its training data and results
locally. [View the solution animations](ddrom-diffusion/README.md#solution-animations).

### Hydrodynamics

The [Sod shock tube](ddrom-hydrodynamics/shock-tube/README.md) compares POD and autoencoder DD-FEM with full discontinuous Galerkin and the exact Riemann solution. [Watch the waves evolve](ddrom-hydrodynamics/shock-tube/results/sod.gif) · [Compare the speed–accuracy Pareto fronts](ddrom-hydrodynamics/shock-tube/README.md#speed-versus-accuracy).

The [2D four-quadrant Riemann problem](ddrom-hydrodynamics/four-quadrant/README.md) compares full DG, POD and shallow sparse autoencoders with tanh and rational activations. The default uses the revised 64-case rational decoder. [Watch full DG, coarse DG and two-rate POD/DG](ddrom-hydrodynamics/four-quadrant/results/two-rate-dg-comparison.gif) · [Eight-shock Pareto gate](ddrom-hydrodynamics/four-quadrant/README.md#eight-shock-pareto-gate).

The [periodic Kelvin–Helmholtz example](ddrom-hydrodynamics/kelvin-helmholtz/README.md) assembles frozen POD and autoencoder tiles on extended domains and compares them with Taylor–Hood full FEM.

The [Rayleigh–Taylor example](ddrom-hydrodynamics/rayleigh-taylor/README.md) transfers POD and autoencoder tiles from unit-square donors to a 1 × 4 Boussinesq flow. The low-cost POD sweep covers the full measured coarse FEM frontier in velocity, vorticity, and concentration. [See the local-to-global workflow](ddrom-hydrodynamics/rayleigh-taylor/README.md#from-local-training-to-the-global-solve) · [Compare accuracy and speed](ddrom-hydrodynamics/rayleigh-taylor/README.md#accuracy-and-speed)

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

## Biology applications

The [biology examples](ddrom-biology/README.md) have their own setup and
include videos, measured timings and reproduction instructions. The
[vascular network](ddrom-biology/vascular-network/README.md) reuses a basis
trained on isolated vessels to simulate pulsatile flow through 31 bifurcations.
Two 2D examples compare full and reduced flow through three bifurcations with
[rigid walls](ddrom-biology/vascular-flow-2d/README.md) and
[compliant walls](ddrom-biology/vascular-fsi/README.md). The
[lung sheet](ddrom-biology/lung-tissue/README.md) models cyclic inflation
with local stiffening. The [cardiac sheet](ddrom-biology/cardiac-sheet/README.md)
models a traveling contraction across rotating fibers.

Start with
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

## Tests

Run the unit and numerical regression suite from the repository root. The
rod contact checks compile C++17 kernels with `c++` (or `CXX`).

```bash
conda env create --file tests/environment.yml
conda activate bu-nm-rom-tests
python -m pytest
```

`python -m pytest -m regression` runs the small solver and workflow cases.
`python -m pytest -m 'not regression'` runs the unit checks. GitHub Actions
runs both on pull requests and on pushes to `main`.

The ERF tests check tracer and vortex trajectories against independent references, compile the native kernels, and compare a short density-current solve with a separately computed reference. On Linux, install a C++17 compiler with OpenMP and OpenBLAS development headers and libraries before running pytest.

Hydrodynamics tests cover the Sod shock tube, conservative learned elements, and the four-quadrant shock interaction. They verify that the two-rate patch solver recovers monolithic DG and check complete-basis recovery and frozen-model solves for periodic Kelvin–Helmholtz flow. [Two-rate POD/DG comparison](ddrom-hydrodynamics/four-quadrant/README.md#two-rate-poddg-dd-fem-against-coarse-dg)

The Rayleigh–Taylor tests exercise donor generation, POD fitting, native quadrature, complete-basis recovery, and cross-mesh scoring.

The suite checks Burgers residuals and Jacobians, the shared nonlinear decoder
and its reduced assembly, periodic Navier–Stokes partitioning and time stepping,
and convergence and reconstruction in the 1D diffusion example. The vascular
tests verify flow conservation, the archived trajectory and a retrained
model with a different inlet pulse. Other biology tests cover 2D vessel flow
and wall coupling, lung inflation, cardiac and plant sheet equilibrium,
leaf force assembly, rod mesh refinement and contact updates. Comparisons use
analytic or discrete references, finite differences, and numerical tolerances.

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
