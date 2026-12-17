# Compression and self-contact in a connected 3D lattice

[![The lattice compresses until opposing bowed struts touch, then unloads. The inset shows the gap and contact force.](results/continuum/DD-FEM-1000-solid-plates.png)](results/continuum/DD-FEM-1000-solid-plates.mp4)

[Watch the full-resolution MP4](results/continuum/DD-FEM-1000-solid-plates.mp4) · [View the results card](results/continuum/optimized/summary1000.png) · [Read the performance report](results/continuum/optimized/README.md)

Nine deformable neo-Hookean plates join ten tiers of bowed struts. The plates and struts share mesh faces. As the specimen shortens, opposing struts bend into contact and exchange normal force. The example follows 33 equilibrium states through 6% compression and back to zero load. The same component bases and positive quadrature rules are used at both sizes. DD-FEM samples 244 of 768 quadrature points per strut and 128 of 1,728 per plate tile. Static condensation leaves 144 global displacement unknowns for the ten-tier solve.

| Physical struts | Full FEM cycle | DD-FEM cycle | Speedup | Relative displacement error at 6% | Relative top reaction error at 6% |
|---:|---:|---:|---:|---:|---:|
| 64 | 1.689 s | 0.107 s | 15.84× | 0.02641% | 0.01408% |
| 1,000 | 6.071 s | 0.240 s | 25.25× | 0.00732% | 0.01401% |

Times are medians of three matched single-threaded trials. Both solvers exploit the same reflection symmetry. For 1,000 physical struts, each solver computes one full-height column of 20 struts and nine plate tiles. Peak local strut displacement error relative to the lower attachment was 0.08263%. At every state DD-FEM and FEM identified the same active contact pairs, including all 1,500 pairs at peak compression.

Contact is frictionless between predefined opposing nodes. A full-order tangent check found a lateral instability at 4% compression. The movie follows the symmetric equilibrium branch through peak compression and unloading. [Geometry, boundary conditions and stability checks](results/continuum/README.md)

## From local training to the global solve

```mermaid
flowchart LR
    A["Compression snapshots from small solid models<br/>Reuse the strut modes and harmonic lifts<br/>Fit plate modes from a six-strut specimen<br/>and positive quadrature from local fields"]
    B["Assemble ten tiers and nine plates<br/>Strut ends share plate-face displacements<br/>Condense interiors to 144 displacement<br/>unknowns on the symmetry-reduced column"]
    C["Solve displacement and active contact constraints<br/>Reflect the column into the 1,000-strut lattice<br/>Recover gaps, normal forces and platen reaction"]
    A --> B --> C
```

## Reproduce the results

From the repository root, use a Python environment with a C99 compiler available as `cc`. Rendering also requires FFmpeg with the libx264 encoder.

```sh
python -m pip install -r ddrom-lattice/requirements.txt
cd ddrom-lattice/contact/self_contact
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmark_solid_eqp.py
python check_solid_eqp.py
python animate_continuum.py
```

The benchmark runs full FEM, the earlier DD-FEM solver, and optimized DD-FEM for both sizes using the archived bases and quadrature rules. The check independently evaluates equilibrium, contact, and reduced tangents against nodal assembly. The renderer writes `results/continuum/DD-FEM-1000-solid-plates.mp4` and its peak-frame PNG. The last nine seconds of the movie show the timings and peak errors from the local run.

To check the published fields without rerunning the benchmark, run `python check_solid_eqp.py` directly. To refit the component quadrature from the six-strut training fields, run `python solid_eqp.py` before benchmarking. The [reference solver instructions](results/continuum/README.md#reproduce) also cover regenerating the plate basis and solving the full-width 64-strut specimen as an independent symmetry check.
