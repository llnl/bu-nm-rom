# Adaptive DD-FEM supercoiling performance

[Animated example and reproduction instructions](README.md) · [Raw timings](rank_times.json) · [Per-step checks](rank_metrics.json)

This dimensionless rod benchmark follows the symmetric equilibrium branch from 0.89 through 2.00 turns. It uses 64 patches, eight elastic integration sites per independent patch and a frozen POD basis trained on two-patch rods. The reported errors measure agreement with a 4,096-element full FEM reference. This synthetic mechanics model has no molecular calibration.

## Adaptive results

Adaptive DD-FEM achieved a **7.76× online speedup** over full FEM with the
standard Newton loop. At fixed rank, the speedup was 7.03×. The last two
rows include an additional optimization specific to the reduced solver.

| Solver | Median time for 112 equilibria | Speedup over full FEM |
|---|---:|---:|
| Full FEM | 2.2934 s | 1.00× |
| Standard fixed 12 modes | 0.3263 s | 7.03× |
| Previous adaptive solver | 0.2955 s | 7.76× |
| Compiled Newton loop, fixed 12 modes | 0.1774 s | 12.92× |
| Compiled Newton loop, adaptive 6 or 12 modes | 0.1694 s | 13.54× |

Compiling the adaptive Newton loop reduced its median time by 42.7%, a further 1.74× speedup. These are ratios of median times from five runs on Apple Silicon, reversing the order each round. The adaptive time ranged from 0.161 to 0.172 seconds. These numbers include prediction, rank selection, Newton iteration, retries, contact search, linear solves and reconstruction. They exclude compilation, model setup, preparation of the starting states, validation, file output and rendering.

The new C++ loop reuses memory and trigonometric evaluations across the geometry and contact calculations. The reported run used Apple Accelerate for matrix operations and the dense contact solve. Full FEM retains its earlier banded implementation. The fixed 12-mode control uses the new compiled loop and the same outer-arm elimination as adaptive DD-FEM. That control took 0.1774 seconds, so most of the improvement came from compiling the loop. Rank selection saved a further 4.5% in the median, with overlap between individual timings.

The compiled loop retried four trial increments through the original implementation near the onset of contact. Two had no active pairs and two exceeded the Newton step bound. No pivot fallback was needed. All 112 stored states matched the earlier adaptive solver in selected ranks, Newton iteration counts and contact identities. The maximum absolute differences were 2.49 × 10⁻¹⁴ in centerline coordinates and 1.15 × 10⁻¹⁰ in total normal force. The [earlier fixed-rank study](README.md#from-a-single-loop-to-a-supercoil) has separate timings.

| Error relative to full FEM | Fixed 12 modes | Adaptive |
|---|---:|---:|
| Largest relative displacement error | 0.045580% | 0.045579% |
| Final relative displacement error | 0.0001710% | 0.0001706% |
| Final relative normal force error | 0.001471% | 0.001464% |

Between 8 and 36 of the 64 patches used six modes, averaging 9.89 modes per patch across the simulation. Purple shows six modes, teal shows 12, and the strip below the rod lists all patches in arc-length order. Orange marks show the midpoints of loaded pairs. The identities of the contacting pairs matched fixed-rank DD-FEM at all 112 saved states. Full FEM and both DD-FEM ranks resolved two loaded regions from 1.44 through 1.69 turns. The force law uses a compliant shell, so forces can act across a small positive gap.

## Interpreting the results

Displacement error divides the Euclidean norm of the centerline difference at all 4,097 nodes by the norm of the full FEM displacement from the straight rod. Total normal force sums the magnitudes of the compressive pair forces once per pair. The adaptive rank threshold was selected for this loading path. Both models assume mirror symmetry and use the same compliant contact shell. The results do not establish accuracy for asymmetric loading or other geometries.
