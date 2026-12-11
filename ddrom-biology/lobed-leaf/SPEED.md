# Faster adaptive DD-FEM on the five-lobed sheet

The optimized solver took **0.794 s** for the six pressure loads, down from **1.074 s** in the same benchmark. The median online time fell by 26.1%. The maximum relative L² difference from the original adaptive displacements was 1.28 × 10⁻⁹ across six equilibria.

[Five-run measurements](results/speed_results.json) · [Independent residual checks](results/packed_checks.json) · [Full FEM comparison](results/speed_full.json) · [Sampling rules](README.md#sampling-rules)

## Full FEM comparison

A separate comparison alternated the full FEM and optimized adaptive trajectories three times each. The full FEM median was 6.169 s and the adaptive median was 0.766 s, giving **8.05× online speedup**. The two benchmarks use different batches of runs. Each ratio uses medians from its own batch. The full FEM fields matched the saved reference at every step.

## Interleaved benchmark

The five variants each occupied every run position once. Every trajectory started unloaded with a fresh sparse factorization. Model construction was timed once per variant. Online time includes predicting, nonlinear iterations, assembly, numerical factorization, interface solves and reconstruction. It excludes offline fitting, model setup, validation, plotting and disk access. Results use double precision on Apple Silicon with Accelerate.

| Compact DD-FEM variant | Setup | Median online | Online range | Interface solves | Final displacement error |
|---|---:|---:|---:|---:|---:|
| Original adaptive |0.709 s|1.074 s|1.058–1.253 s|45|0.302%|
| Adaptive with new predictor and shorter mixing history |0.702 s|0.874 s|0.856–0.916 s|33|0.302%|
| Optimized adaptive with paired interface storage and packed samples |0.813 s|0.794 s|0.761–0.986 s|33|0.302%|
| Original integration over all 144 triangles |0.688 s|1.043 s|0.992–1.090 s|44|0.112%|
| All 144 triangles with optimized predictor, mixing and interface storage |0.767 s|0.808 s|0.763–0.844 s|33|0.112%|

The original and optimized adaptive setup plus median solve totals were 1.784 and 1.608 s, respectively. Setup is reusable for the same geometry, basis, sample locations and weights. The prior fitting cost is separate. The adaptive and optimized all-triangle timings overlap. Full integration remains the better choice for displacement accuracy on this mesh. Both displacement errors are measured relative to full FEM.

## Where the savings come from

* The first linear correction gives the displacement derivative at zero load. A Hermite polynomial combines it with the earlier equilibria to predict the next displacement. The pressure ramp has six equally spaced increments. Anderson mixing retains three corrections. All variants perform seven numerical factorizations. The adaptive iteration counts drop from 10, 10, 7, 6, 6, 6 to 9, 7, 5, 5, 4, 3.
* On macOS, the solver stores the 49,744 interface unknowns in adjacent pairs for sparse Cholesky. The coupled system and its dimension are unchanged. The extra setup appears in the table.
* Cells with the same active triangles share an operator. Each of 92 patterns retains the original cell-specific weights. Packed gradient evaluation and stress projection operate on 371,636 sampled triangles per residual, skipping 119,116. The accelerated tangent rank update skips inactive rows. One dense tangent product still spans 144 columns and the workspace retains full-width indexing. The last two optimizations were timed together.
* Only the predictor and linear algebra changed. The pretrained basis, sampling rules, load steps and 1e−9 residual tolerance are fixed. No reference solution is used in the predictor. These measurements concern one synthetic leaf and one pressure path.

## Checks

At all six equilibria the original residual evaluation, applied to the optimized displacements projected back to local coordinates, gave a maximum free residual of 9.39 × 10⁻¹⁰ or less. Native and NumPy packed force differences from the original force were below 2.5 × 10⁻¹⁴ in absolute value. The checks also verified continuity, stem constraints, positive determinants on all triangles and absence of proper crossings along the outer boundary. Only the force kernel was separately cross-checked in NumPy. Reported trajectory timings use the compiled macOS kernels.

## Reproduce

Use Python 3.11 or later in this directory. Install the dependencies in a virtual environment. The packaged basis and sampling rules are ready to use.

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
if [ "$(uname)" = Darwin ]; then
  clang++ -std=c++17 -O3 -ffast-math -dynamiclib material.cpp -framework Accelerate -o material.dylib
  clang++ -std=c++17 -O3 -Wno-deprecated-declarations -dynamiclib sparse.cpp -framework Accelerate -o sparse.dylib
  clang++ -std=c++17 -O3 -Wno-deprecated-declarations -dynamiclib packed.cpp -framework Accelerate -o packed.dylib
fi
python optimized.py
python speed_benchmark.py
python check_packed.py
python speed_full.py
```

The first script regenerates the reference. The second writes speed_fields.npz and speed_results.json. The third checks each optimized state independently. The last runs the alternating full FEM comparison. Rerunning scripts replaces their generated results. Without the native libraries, the code uses NumPy and SciPy with scalar interface storage. The published JSON reports in the results directory are preserved.
