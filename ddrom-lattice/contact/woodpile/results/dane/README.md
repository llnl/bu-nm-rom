# 8 × 8 woodpile compression on Dane

**On 32 cores, adaptive DD-FEM reached 50% compression in 22 minutes. Full FEM took 179 minutes, giving an 8.14× online speed-up.** The relative load-curve error was 1.27% across 20 prescribed states. Both methods detected the same first contacting layers, one refinement increment apart.

[Reproduce the benchmark](../../DANE.md) · [Check the data](../../check_dane.py) · [View the scaling sweep](#scaling-before-self-contact)

## Loading through self-contact on 32 cores

![Force and cumulative online time through 50% compression](compression.png)

| Measurement | Full FEM | Adaptive DD-FEM |
|:--|--:|--:|
| Online solve time | 10,755.27 s (179.25 min) | 1,320.65 s (22.01 min) |
| First contact between layers 3 and 5 | 26.625–26.750% | 26.750–26.875% |
| Load at 50% compression | 1,056.36 N | 1,075.53 N |
| Nonlinear evaluations | 3,619 | 2,821 |
| Final coordinates | 315,562 | 38,918 |
| Smallest final gap between parallel struts | 1.441 µm | 1.442 µm |
| Detected surface intersections | 0 | 0 |

Both methods captured the load drop from 30% to 32.5% compression. At the final compression, both reported contact between layers 1 and 3 and between layers 3 and 5. The contact indicator uses a positive clearance threshold of 1.5 µm. Its first activation brackets the event to within 0.125 percentage points of compression.

The two models use six alternating filament layers, the same 73,728 hexahedra in a symmetry quarter, identical prescribed platen displacements and free outer edges. DD-FEM starts with 31,126 coordinates from the 2 × 2, 4 × 4 and 6 × 6 training cases. The empirical quadrature retains 440,104 of 589,824 volume points. After the load drop, adding late coupon modes and eight contact-based enrichments brings the trial space to 38,918 coordinates.

### Accuracy and verification

- The relative L2 error in the load vector is **1.274%**. DD-FEM overpredicts the final load by 19.17 N (1.815%), the largest pointwise relative force error.
- The symmetry-weighted relative L2 displacement error is **1.864%** at the final state and peaks at **2.075%** at 32.5% compression.
- Independent reassembly gave a peak full FEM residual of 1.76e-7 and a peak projected DD-FEM residual of 1.21e-8. Both satisfy the 2.05e-7 check in their respective spaces. All eight enrichments were independently reconstructed.
- The minimum element Jacobian bounds stayed positive (1.09e-4 and 9.46e-5). The maximum relative reaction imbalances were 7.17e-6 and 1.74e-10. Collision searches found no intersections at the accepted states.

[Twenty matched load levels](independent.csv) · [Validation summary](validation.json) · [Contact and enrichment checks](contact.json)

## Scaling before self-contact

![Online solve times and parallel speed-ups](scaling.png)

Each entry is one solve from rest through 2.5% and 5% compression. Each scaling column divides that method’s one-core time by its time at the listed core count. The last column compares methods at equal core count.

| Cores | FEM (s) | FEM scaling | DD-FEM (s) | DD-FEM scaling | FEM / DD-FEM time |
|--:|--:|--:|--:|--:|--:|
| 1 | 280.39 | 1.00× | 41.22 | 1.00× | 6.80× |
| 2 | 191.28 | 1.47× | 23.64 | 1.74× | 8.09× |
| 4 | 137.82 | 2.03× | 14.19 | 2.91× | 9.72× |
| 8 | 112.86 | 2.48× | 10.06 | 4.10× | 11.22× |
| 16 | 106.17 | 2.64× | 10.81 | 3.81× | 9.82× |
| 32 | 103.00 | 2.72× | 10.84 | 3.80× | 9.50× |

DD-FEM was fastest at **8 cores**. The full model was fastest at **32 cores**, which also minimized combined time, 113.83 s. This criterion selected the common count for the long comparison. The short tests do not establish the optimal count during self-contact. Each setting was timed once, so small differences between 16 and 32 cores may include run-to-run variability.

Across the sweep, both methods kept the same nonlinear evaluation counts (53 full and 39 reduced). The largest change relative to the corresponding one-core result was 1.35e-11 or less in the load vector and 1.11e-14 or less in the displacement fields. The model-to-model load-curve error stayed at 0.134% in the short test.

[Scaling measurements](scaling.csv) · [Timings and residuals](scaling.json)

## Timing and provenance

The online timers count the main load path, including updates to the reduced basis during the solve. They exclude offline training, initial model setup, separate refinement of first contact, output and independent audits. Both methods ran sequentially in one shared-memory process per solve with the LP64 oneMKL PARDISO backend. The node used one 32-CPU task and no MPI.

The 8 × 8 sweep took 19 min 16 s on one Dane node. A second step on the same node took 3 h 41 min 25 s for both 50% trajectories, refinement and verification. Both steps completed successfully. The launcher now runs these stages back to back. See [the reproduction guide](../../DANE.md) for environment and timing details.

In a separate [2 × 2 smoke test](scaling2.json) through 5% compression, the one-to-eight-core speed-ups were 1.41× for full FEM and 1.77× for DD-FEM. The eight-core solve times were 6.53 s and 1.71 s, respectively. In both datasets, the host and job fields use common labels within each sweep. The numerical data are unchanged.
