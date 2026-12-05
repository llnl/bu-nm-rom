# Biology applications of DD-FEM

These standalone examples explore how a data-driven finite element method
(DD-FEM) can reuse local proper orthogonal decomposition (POD) bases across
larger domains. Each example has its own reproduction instructions.

## Plant tissue mechanics

[Run the example and inspect the benchmark](plant-tissue/README.md) ·
[Watch the video](plant-tissue/Plant-Tissue-DD-FEM.mp4)

Can a basis trained on nine cells predict how 900 cells bend? A pressure
gradient bends a clamped sheet of elastic chambers. The reduced model uses
the same local basis and 96 sampled triangles in every cell.

![A 3 × 3 training patch and the full and reduced 30 × 30 simulations](plant-tissue/preview.gif)

On the reported Apple Silicon run, hyper-reduced DD-FEM took **0.374 s**
versus **3.998 s** for optimized full FEM across five load steps. This gives
a **10.69× online speedup** and **0.718% final relative displacement error**.
Times are medians of five runs and exclude training and setup.

This synthetic mechanics benchmark measures agreement with full FEM. It has
no experimental calibration or biological validation. Its conforming interface
bases are specific to this example and differ from the shared-decoder method
in the repository's original paper.

## Five-lobed leaf with adaptive sampling

[Run the leaf example](lobed-leaf/README.md) · [Performance report](lobed-leaf/SPEED.md) · [Video](lobed-leaf/adaptive_density.mp4)

The same nine-cell training problems supply local displacement data for a
3,408-cell sheet with five tapered lobes. Each cell uses 100, 112 or 128
sampled triangles, depending on its position and loading.

![Six pressure steps and the sampled triangles in three leaf cells](lobed-leaf/adaptive_density.gif)

Across six pressure steps, the adaptive solver took **0.766 s** versus
**6.169 s** for full FEM, an **8.05× online speedup** with **0.302%**
final relative displacement error. The reference is a synthetic elastic
sheet with no experimental calibration.
