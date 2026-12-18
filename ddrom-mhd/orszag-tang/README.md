# Orszag–Tang MHD with intrusive DDFEM

POD-DDFEM and autoencoder DDFEM solve the projected finite-volume equations
inside Athena++ on a periodic 6×6 array of vortices. Both use frozen patch
models trained on five 1×1 cases and one 3×3 case at 512 cells per unit
length. The 6×6 reference enters only when scoring the final state at t = 1.

![Pareto curves of relative state error versus CPU speedup for coarse Athena++, POD-DDFEM and autoencoder DDFEM](figures/pareto.png)

**Both DDFEMs improved on Athena++ at 52 cells per vortex side (312²).**
With predictor increment reuse, POD-DDFEM reduced error from 28.78% to 28.50%
and used 16.9% less CPU time. Autoencoder DDFEM reached 28.54% with 12.6%
less CPU time. Athena++ gave the lowest error on the finest comparison
mesh (816²). These results cover one test layout.

Each curve joins the nondominated measurements for one solver. Points
use median CPU time from three launches on 12 OpenMP threads, including
final output and mapping onto the 3072² reference grid. Speedup includes
the effect of mesh coarsening. Error is the relative Euclidean norm over
density, both momenta, total energy and both staggered magnetic fields.
All native controls enter the comparison, including those with small
mean energy drift. The curves exclude single runs and full-sampling checks.

## How the solvers work

The [C++ patch solve](transfer_stage.cpp) preserves the four hydro means.
POD-DDFEM projects the fluctuations onto a shared basis. Autoencoder DDFEM
uses the same test space and decodes additional modes in its orthogonal
complement. Patches retain their full local state if projection fails
accuracy or positivity checks. Magnetic faces evolve by constrained
transport (CT).

The [sampler](transfer_sampling.cpp) evaluates the first predictor and
every corrector in full. The spatial variant refreshes rotating rows of
corner electric fields and the HLLD face fluxes needed by those corners.
Other rows reuse the previous corrector values before applying the
conservative divergence and CT curl. A second variant extrapolates the
midpoint using the previous accepted increment scaled by the timestep
ratio. This changes the predictor and skips its flux, CT and projection
work after the first step. Both variants use the full HLLD and CT
operators plus a patch solve on every corrector.

<details>
<summary>Build and test the residual, Jacobian and C++ solvers</summary>

Use the [test environment](../../tests/environment.yml), a C++17 compiler,
make, curl, OpenMP and OpenBLAS on Linux or Accelerate on macOS. From the
repository root, run the following commands. On macOS add
`--omp /path/to/libomp/prefix` to each `build_transfer.py` invocation.

```bash
export PYTHONPATH="$PWD/ddrom-burgers/src:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1 MPLBACKEND=Agg
cd ddrom-mhd/orszag-tang
python build.py
rev=$(python -c "from build import VORTEX_REV; print(VORTEX_REV)")
curl -fL "https://codeload.github.com/PrincetonUniversity/athena/tar.gz/$rev" -o .build/athena-vortex.tar.gz
python build.py --vortex --online --archive .build/athena-vortex.tar.gz
python build_transfer.py
python build_transfer.py --reduced
python build_transfer.py --sampled
python build_transfer.py --history
python verify_ot.py
python verify_jacobian.py
cd ../..
python -m pytest -q tests/test_ot*.py
```

The [residual](ddom_ot.py) owns one left and one bottom magnetic face
per cell. The [Jacobian](ot_jacobian.py) assembles differentiated HLLD
and CT stencils in sparse form. Tests compare the derivative with finite
differences and check sampled predictor values and operator counts against
an independent full-grid assembly, including periodic block boundaries.
These checks use synthetic models and require no training data.

</details>

<details>
<summary>Repeat the 6×6 benchmark with the original frozen models</summary>

Start in `ddrom-mhd/orszag-tang` after building. The benchmark needs the original
`results/transfer/models/frozen.json` and twelve `.ot` files. Weights
and trajectories are local. The [runner](run_sampled_transfer.py) verifies
the [model hashes](frozen_models.json) and the small-domain training split.
The reference command is needed only if the existing reference is absent.

```bash
python transfer_cases.py 6 0 512 --block 128 --threads 12
for rep in 0 1 2; do python run_sampled_transfer.py --rep "$rep"; done
for rep in 0 1 2; do python run_sampled_transfer.py --history-only --rep "$rep"; done
python score_sampled_transfer.py --history
python plot_sampled_transfer.py
```

The sweep includes 4×4, 8×8 and 16×16 patches at ranks 12 and 24. The
lowest validation error in each family selected 4×4 patches and rank 24
for repeated trials. The plotted DDFEM runs require positive states,
at least one reduced patch update, maximum magnetic divergence below
10⁻⁸ and maximum drift in field means below 10⁻¹⁰. The
[scorer](score_sampled_transfer.py) saves individual and aggregate
measurements under `results/transfer_sampling/tables/`.

For a separate fit, [transfer_data.py](transfer_data.py) reads 1×1
trajectories from `results/vortex512` and a 3×3 trajectory generated
with `python transfer_cases.py 3 0 512 --block 128 --threads 5 --stride 5`.
The 1×1 files use the HDF5 output of
[ideal-ot-athena](https://github.com/youngkyu-kim/ideal-ot-athena/tree/09e6d6c1efde939d2824dfd3bc379dafa5b48f35).
[train_transfer.py](train_transfer.py) requires PyTorch and a ZIP archive of
[ideal-ot-ae](https://github.com/youngkyu-kim/ideal-ot-ae/tree/87c30c7c36f2690e90b6f90588ee676eac24e907).
Use a separate working directory to preserve the frozen weights. A new fit
can be evaluated with `transfer_cases.py --model`.

</details>
