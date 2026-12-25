# Adaptive DD-FEM for rod supercoiling

The outer arms of a twisting rod start nearly straight. As the coil grows, more patches need the full basis. The adaptive solver uses six of the original 12 POD modes on the straighter ends and all 12 in the coiled region. No retraining is required.

[![Purple patches use six modes and teal patches use twelve](adaptive.png)](adaptive.mp4)

[Performance report](SPEED.md) · [Reproduction instructions](#reproduce-the-adaptive-benchmark) · [Video](adaptive.mp4) · [Two contact regions](adaptive-two-regions.png) · [Final state](adaptive.png) · [Accuracy and ranks](rank_metrics.json) · [Five-run timings](rank_times.json)

## From local training to the global solve

```mermaid
flowchart LR
    A["Two-patch end-load training gives<br/>12 interior angle modes in frozen.npz<br/>Use six on straight arms and twelve near bends"]
    B["64 patches on the whole rod<br/>Solve one symmetric half with 32 patches<br/>Neighbors share azimuth, elevation and spin"]
    C["Condense interior Newton corrections<br/>Include contact on the reflected centerline<br/>Recover extension and normal contact forces"]
    A --> B --> C
```

![Parent two-patch training geometry and three retained angle modes](../../rod.png)

The adaptive solver selects columns from the [frozen angle basis](frozen.npz).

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

The compiled loop retried four trial increments through the original implementation near the onset of contact. Two had no active pairs and two exceeded the Newton step bound. No pivot fallback was needed. All 112 stored states matched the earlier adaptive solver in selected ranks, Newton iteration counts and contact identities. The maximum absolute differences were 2.49 × 10⁻¹⁴ in centerline coordinates and 1.15 × 10⁻¹⁰ in total normal force. The earlier fixed-rank study below has its own timing and media files.

| Error relative to full FEM | Fixed 12 modes | Adaptive |
|---|---:|---:|
| Largest relative displacement error | 0.045580% | 0.045579% |
| Final relative displacement error | 0.0001710% | 0.0001706% |
| Final relative normal force error | 0.001471% | 0.001464% |

Between 8 and 36 of the 64 patches used six modes, averaging 9.89 modes per patch across the simulation. Purple shows six modes, teal shows 12, and the strip below the rod lists all patches in arc-length order. Orange marks show the midpoints of loaded pairs. The identities of the contacting pairs matched fixed-rank DD-FEM at all 112 saved states. Full FEM and both DD-FEM ranks resolved two loaded regions from 1.44 through 1.69 turns. The force law uses a compliant shell, so forces can act across a small positive gap.

## Rank selection and checks

At each trial increment the solver extrapolates the two preceding solutions. Starting at each outer end, it keeps the first six frozen modes while the Euclidean change in the two predicted tangent angles across each patch stays at or below 0.05 radians. At the first larger bend it returns to 12 modes through the middle. The first loaded patch and its outer neighbor always use all 12 modes. Contact moving outward can restore modes during Newton iteration. The rotation angles shared by adjacent patches are always retained. The selector uses only the reduced solution. The threshold and rank were selected on this test case, so transfer to other loads remains untested.

The contact-free outer section has no direct contact derivative. The solver eliminates this section with one residual column, solves the contact correction on the remaining patches, then recovers the outer displacement. Six-mode patches also use smaller local stiffness matrices. The control uses this same elimination and keeps all 12 modes. The rod, sampling points, symmetry, contact law, load increments and restart states are unchanged.

A separate whole-rod calculation recomputes the retained equations, reaction forces and segment clearance at every saved state. The largest absolute residual in the retained equations was 2.65 × 10⁻¹⁰ or less. Reinstating the omitted equations for diagnosis gave a peak residual of 0.00274. The adaptive state therefore satisfies its projected equations to solver tolerance. The nearly identical displacement and load errors describe these measured outputs only.

## Reproduce the adaptive benchmark

Use Python 3.11 or newer, a C++17 compiler and FFmpeg. From the repository root, run `cd ddrom-biology/elastic-rod/supercoil/multi` before the commands below. The compiled loop uses a recent Accelerate SDK on macOS. On Linux it uses CBLAS and LAPACKE when pkg-config can find the openblas and lapacke packages (on Debian or Ubuntu, install pkg-config, libopenblas-dev and liblapacke-dev). With those libraries absent, the standard adaptive loop runs. Check the compiled_loop field in rank_metrics.json before interpreting the comparison. The included restart states are sufficient. Run the optional seeds.py script to recreate them.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python rank_benchmark.py
python rank_check.py
python render.py --adaptive
```

The first command after environment setup times five configurations and writes full.npz, sampled.npz, control.npz, prior.npz, adaptive.npz and rank_times.json. The checks produce rank_metrics.json. Rendering recreates the adaptive GIF, MP4 and both PNGs. Run adaptive.py alone for a single adaptive solve. The two benchmarks share the full and fixed-rank solution files.

---

# From a single loop to a supercoil

A tensioned rod develops two separate regions of compressive force as it twists. Both full FEM and DD-FEM resolve two regions from 1.44 through 1.69 imposed turns. At 1.70 turns they join into a growing band. These are observations at increments of 0.01 turn.

[![Normal forces and extension during twisting](multicontact.png)](multicontact.mp4)

[Video](multicontact.mp4) · [Two regions at 1.60 turns](two-regions.png) · [Final state](multicontact.png) · [All measurements](metrics.json) · [Timings](timing.json) · [Solver comparison](comparison.json) · [Contact refinement](refinement.json)

## Results

| Quantity | Full FEM | Hyper-reduced DD-FEM |
|---|---:|---:|
| Elastic integration sites per half-domain assembly | 2,048 | 256 |
| Previous compiled solver, 112 equilibria | 3.036 s | 0.521 s |
| Optimized median, 112 equilibria | 2.495 s | 0.443 s |
| Axial extension at 1.60 turns | 3.89214 | 3.89219 |
| First and second region loads at 1.60 turns | 5.11123 and 6.23030 | 5.11124 and 6.23008 |
| Axial extension at 2 turns | 2.80032 | 2.80033 |
| End torque at 2 turns | 1.652768 | 1.652767 |
| Total normal force at 2 turns | 18.66529 | 18.66502 |

The optimized DD-FEM solve was **5.63× faster than optimized full FEM** and **1.18× faster than the previous DD-FEM solver**. Both comparisons use fresh median timings. The maximum relative centerline displacement error was **0.0456%** at 0.90 turns. At 2 turns it was **0.000171%**, and the relative error in total normal force was **0.00147%**. Displacement error is the Euclidean norm of the difference over all 4,097 nodes divided by the full FEM displacement norm relative to the straight rod. Total force sums compressive pair magnitudes once per pair.

Five runs per solver alternated order on Apple Silicon. Each timer includes prediction, adaptive subdivisions, equilibrium iterations, reconstruction, contact search and force updates. It excludes preparing the two starting states, model initialization, diagnostics, disk I/O and rendering. The measured ratio is specific to these implementations. Both apply a dense low-rank correction to a banded solve. Dense contact Jacobians can be expensive in full FEM.

## Where the speedup comes from

The new routine computes the pair forces, distributed loads and contact tangent factors together in C++. It reuses storage across Newton iterations. Each contact chord depends only on the rod from its first site to midspan. The dense contact update skips the portion before the earliest contributing patch or element, where the derivative vanishes. The final displacement correction still spans the entire rod. No contact sites or modes were dropped.

Both full FEM and DD-FEM received the update. The baseline solver already compiled the centerline reconstruction, contact search, elastic assembly and chord derivatives. Relative to this baseline, DD-FEM used 14.9% less online time and full FEM used 17.8% less. Their previous speed ratio in these runs was 5.83×. The measurements in [timing.json](timing.json) include all five runs per configuration.

On iterations with contact, both solvers assemble forces and stiffness together in C++. For equal bending moduli and zero rest strain, the bending energy is independent of the material spin angle. This lets the kernel evaluate the same derivatives with fewer intermediate arrays. The spin rate still contributes to twist. The original Python implementation handles contact-free iterations. Compilation is excluded from all online timings.

For DD-FEM the C++ kernel accumulates angular derivatives from each contact site to the end of its patch. Pairs reuse these partial sums. Static condensation eliminates 12 private coefficients on each of 32 independent patches from the banded part of the Newton system. This leaves 99 frame variables including prescribed angles, down from 483. The solver recovers all 384 interior coefficients for the residual and contact right-hand sides before applying the coupled contact correction. A small pivot or nonfinite solution triggers a pivoted SciPy solve. The benchmark needed no such fallback.

## Method and scope

This is a dimensionless DNA-inspired mechanics benchmark. It makes no molecular or experimental prediction. An inextensible rod of length 8 and diameter 0.36 has bending stiffness 1, torsional stiffness 18 and axial tension 3. Its base frame is fixed. The end tangent stays axial, the tip translates freely and the end spin increases. Zero midpoint elevation selects the loop orientation. Both optimized solvers advance only the first half with half the prescribed spin at midspan, then reconstruct the other half by symmetry. They search the entire reconstructed rod for contacts between opposing arms, combine reflected pairs and omit identically zero chord derivatives. The DD-FEM implementation reuses sums of local angular derivatives and combines residual and tangent assembly in one pass. It retains all eight elastic samples on each of 32 independent patches.

The half-domain stopping tolerance is 3e-10. Separate whole-rod verification tests every free residual against 1e-9 at each saved equilibrium. Across 112 states, the largest absolute change in any DD-FEM nodal coordinate from the previous compiled solver was below 1e-12. The identities of the contacting pairs agreed at every step. The comparison also checks the compiled contact search against SciPy and the residuals and stiffness matrices against Python under spatially varying test loads at all 112 states in each model. Finite differences independently check the chord Jacobian at 1.00, 1.60 and 2.00 turns. The shortcut requires mirror symmetry and cross-arm contacts. Same-arm contact is outside this implementation’s scope. This does not establish stability against asymmetric disturbances or predict dynamic transitions.

The 64 patches reuse a single frozen basis trained on two-patch helical rods, with 12 interior modes and eight elastic quadrature sites per patch. Local coordinates point outward from midspan. Adjacent patches share frame angles. Contact uses the reconstructed centerline. The restart file contains independent pre-contact states at 0.87 and 0.88 turns for each solver. No full FEM test states initialize the reduced solution. The original basis hash is checked in verify.py.

The earlier single-contact benchmark used a hard constraint. Here a compliant shell allows many simultaneous interactions. Every 16th node is a contact site. Pairs separated by at least 0.5 in arc length exert a normal force of 600000 times the square of the positive part of (0.364 minus separation). Thus loads can act across a small positive core gap. The smallest independently measured segment clearance above diameter 0.36 was 0.002115 across the saved equilibria. No continuous-in-time nonpenetration claim is implied. The solver subdivides unsuccessful steps and rejects trial states with more than 450 pairs or elevations beyond its angle chart.

Orange marks show projected pair midpoints. The force plot sums loads by first-arm site. A gap greater than 0.065 in first-arm arc length between loaded sites separates regions, and groups carrying at most 1e-6 are discarded. At 1.60 turns the loaded intervals are 2.156–2.313 and 2.594–2.813. The camera rescales to keep the shape visible. Use the extension plot for size comparisons.

At 1.50, 1.60 and 2.00 turns, both models were re-equilibrated from the saved solutions using twice the contact-site density and a quarter of the coefficient to preserve the pair quadrature weight. The count remained two, two and one. Relative displacement changes stayed below 0.022% and total load changes below 0.059%. This tests contact sampling at three states. It does not establish mesh convergence or a hard-contact limit.

## Reproduce

Run in this folder with Python 3.11 or newer, a C++17 compiler and FFmpeg on PATH. The shared library builds in a temporary folder on macOS or Linux. Set CXX to a compiler executable if needed. The native kernels are specialized to this mesh and basis width. For a Python-only run without compilation, use `python run.py python_sampled` or `python run.py python_full`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python seeds.py
python benchmark.py
python verify.py
python compare.py
python check_updates.py
python refine.py
python render.py
```

The optional first script regenerates start.npz from the buckling mode and pre-contact continuation. The benchmark runs four configurations five times each. It writes full.npz, sampled.npz, fused_full.npz, fused_sampled.npz and timing.json. The fused_ prefix identifies the earlier compiled solvers. Verification writes metrics.json and checks the basis, boundary conditions, segment lengths, equilibrium, clearance, loads, zone counts and displacement error. The comparison script checks the optimized solutions against the earlier compiled solvers, tests the compiled derivatives, exercises the pivot fallback and checks batched condensation against SciPy. It writes comparison.json. The update test compares Newton steps from seven perturbed states per model in varying contact order and writes updates.json. Refinement writes refinement.json. Rendering recreates the MP4, GIF and both PNGs using the measured speedup. Outputs are overwritten and wall times vary by system.
