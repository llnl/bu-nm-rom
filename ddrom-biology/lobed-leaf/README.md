# Adaptive DD-FEM on a five-lobed leaf

Can a local basis trained on a 3 × 3 sheet predict how five lobes bend under
different pressures? This synthetic test applies the same compact displacement
basis to 3,408 pressurized cells. The cells share interface displacements,
and the stem is clamped. Each cell has its own coefficients and quadrature
weights. The model has no experimental calibration.

[Video](adaptive_density.mp4) · [Performance report](SPEED.md) · [Raw timings](results/speed_full.json)

Full FEM took **6.169 s** and adaptive DD-FEM took **0.766 s** for six
pressure steps on Apple Silicon. The **8.05× online speedup** uses three
alternating runs per solver and excludes training and setup. The final
relative displacement error was **0.302%**, with **0.157%** relative error
in the ten displacement components at the five tips. In a separate five-run
comparison, the optimized compact model integrating every triangle had
similar runtime and lower displacement error (0.112%).

## From local training to the global solve

```mermaid
flowchart LR
    A["Load a 3 × 3 sheet with 28 pressure patterns<br/>Fit displacement POD modes and augment<br/>with unit-cell responses for rotation_basis.npz"]
    B["Copy the compact map into 3,408 cells<br/>Two neighbors use one interface displacement<br/>Each cell keeps its own interior coordinates"]
    C["Clamp the stem and ramp lobe pressures<br/>Solve interface equilibrium and recover<br/>the displacement field and tip motion"]
    A --> B --> C
```

![Pressure-loaded nine-cell training sheet and a larger plant-tissue solve from the source example](../plant-tissue/comparison.png)

The [compact map](rotation_basis.npz) is reused at every cell. The left panel shows the source training geometry. The [leaf movie](adaptive_density.mp4) shows how quadrature sites vary across the leaf.

## Sampling rules

The compact basis uses rotationally paired POD modes from 28 small training
problems and unit-cell strain and pressure responses. Each cell chooses
samples from 144 triangles using prescribed pressure, neighboring pressure
differences and boundary locations. A periodic expansion response helps
fit the weights. The same rule stays in place during all six load steps.

| Samples | Cells | Typical location |
| ---: | ---: | --- |
| 100 | 1,785 | Lobe and palm interiors |
| 112 | 913 | Transition regions and elevated pressure |
| 128 | 710 | Stem base, margins, tips and large pressure jumps |

The solver evaluates 371,636 of 490,752 triangles per residual. It groups
cells with identical sample locations while retaining cell-specific weights.
No leaf solution enters the fit. The allocation was selected by comparing
candidate profiles on this benchmark. Transfer to other leaves remains untested.

## Reproduce

Run from this directory with Python 3.11 or newer. For the optional native
kernels, use Xcode Command Line Tools on macOS or a C++17 compiler,
pkg-config and OpenBLAS development files on Linux. On Linux the packed
force kernel uses CBLAS and SciPy factors the sparse interface matrix.
Omit the build step to run with NumPy and SciPy.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
./build.sh
python optimized.py
python speed_benchmark.py
python check_packed.py
python speed_full.py
python render.py
```

The first two Python commands generate the reference fields and compare five
solver variants. The check recomputes the equilibrium residual independently
and compares the force kernels. The final benchmark alternates full FEM and
adaptive DD-FEM. The renderer writes the GIF and final PNG. To encode the
video with FFmpeg, run

```bash
ffmpeg -y -i adaptive_density.gif -vf 'fps=20,pad=ceil(iw/2)*2:ceil(ih/2)*2' -pix_fmt yuv420p -c:v libx264 -movflags +faststart adaptive_density.mp4
```

The example includes the original local POD map in `frozen.npz`, the compact
basis in `rotation_basis.npz` and the spatial rules in `density_rules.npz`.
To rebuild the compact basis and rules, run `python periodic.py` followed by
`python fit_rules.py` before generating the reference fields. These commands
replace the packaged fits. Numerical libraries may produce different fitted
rules. Benchmark outputs go in this directory. The [published results](results/)
are separate.
