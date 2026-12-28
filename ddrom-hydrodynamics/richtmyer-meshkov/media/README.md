# A local shock problem and an assembled DD-FEM solve

## The moving interface

![Four synchronized RMI solutions through t = 5.20. The two reduced models and fine DG show twelve persistent fold rows at the end. Coarse DG shows none.](rmi.gif)

This **development example** uses the earlier accurate sampled POD and hybrid autoencoder configurations named `c10`. It is separate from the held-out timing campaign and from the faster shear closures. Fine DG and both reduced solutions use 768 × 192 output cells. Coarse DG uses 576 × 144. All use SSPRK2, CFL 0.50 and the same Mach 1.35 shock on the 4 × 1 domain. The geometry comparison uses the fine discrete solution as a reference. It does not establish physical convergence.

The panels show the heavy-fluid mass fraction Y, scaled from zero to one throughout. The gold box tracks the fine solution's interface and selects the same physical window in every row. The 3× close-ups show the lower period. The dark line marks the displayed half-level. Gold points locate reverse crossings of Y = 0.5 in persistent fold rows of the original FP32 solutions. Row counts cover **both periods**. All four runs saved 105 synchronized states. The GIF displays every other saved time until 4.4, then every saved time through 5.2. It slows near the fold and holds the final state for 2.4 seconds.

The fold test requires a tracer excursion of at least 0.02 on each side of the half-level, axial lobe width of at least 0.01, periodic transverse support of at least 0.015 and persistence for at least three consecutive **saved** states. Fine DG and both DD-FEM runs first satisfy it at t = 4.70 with the same persistent row masks and matching terminal branch cells. Coarse DG has no persistent fold in this run.

## From training to rollout

![A 4 × 4 training tile from a 528 × 192 donor, two neighboring elements sharing an HLLC face flux on the wider 768 × 192 mesh, and the final assembled POD solution.](workflow.png)

1. Each of eight independent training parents supplies 3,200 patches of 4 × 4 cells. The figure shows a sampled window of `train-01` at t ≈ 0.483. Its zero-based lower left cell is (164, 16). Density, two momentum components, total energy and tracer mass enter the fit. The 4 × 4 tile spans 1/48 × 1/48 in physical units. The yellow outline traces the patch geometry into the wider assembly. Only the fitted map transfers to the larger solve.
2. The `t04-r068` map retains 68 learned modes, three analytic modes and five independent means per tile. The `t04-r068-ae4-continued` map adds a rational residual decoder with 11 input coordinates, four hidden units and a four-direction correction. The rank-five transverse POD uses the same eight donor parents with cyclic shifts. Its reconstruction spans 96 rows per column with six sample locations. [Source identities and sample provenance](packet/source.json) include both frozen model hashes.
3. At t = 0 the active region covers fine columns 172 through 247. The right inset enlarges neighboring POD tiles in columns 208–211 and 212–215, rows 20–23, with an oriented shared HLLC flux. Opposite signs give opposite contributions. Mixed-rank seams evaluate all 96 native faces and project the same flux to each side. The active region can change every 32 steps. The two SSPRK stages update the conservative tile and column states. Decoding one period and repeating it gives each full 4 × 1 output. The final field shows tracer mass divided by density.

## Render and verify

The [plotting data](packet/tracer.npz) contain the 105 output times' cell values of (Y) for one verified repeated period in each run, plus a donor snapshot. Values are rounded to eight bits for display. The [source record](packet/source.json) supplies times, display windows, original crossing locations and fold counts. Quantized values are unsuitable for numerical scoring. [Render metadata](render.json) include per-frame decoded RGB hashes, dimensions of the physical window, timing, dependencies and file checksums.

With the project's Python environment, run the following from this directory. Any working directory also works when the path to the script is given. Use a fresh destination for each render.

```sh
python -B render.py --out reproduced
python -B render.py --verify .
```

The renderer uses NumPy, Pillow, contourpy and Matplotlib's packaged DejaVu fonts. The check decodes every frame and tests durations, distinct field regions, infinite looping, reset to frame zero and PNG integrity. It needs neither the solver nor a network connection. Re-encoding on a different software stack can change the bytes. The rendering step checks every composited frame against the image produced in that run.

To regenerate the packet from the original development archive, replace `ARCHIVE_ROOT` below with the directory containing its `runs/` tree. The first two commands above use only the included packet.

```sh
python -B extract.py --archive ARCHIVE_ROOT --out packet-replay
python -B render.py --packet packet-replay --out replay
```

The extractor verifies the prior GIF digest and all four archive and FP32 state hashes, checks the two stage evidence hashes and matched folds, verifies period identity and shared times, and reconstructs the donor window with its recorded seed and sampling protocol. It checks `experiments/rmi_dg_2d/train_models.py` against the hybrid checkpoint. Other inputs reside under `runs/rmi_dg_eqp3`, `runs/rmi_ddonly/coarse_dg/matched/dg-576x144`, `runs/rmi_ddonly/overturning_gif` and `runs/rmi_dg_fine_20261225` in that historical archive. The earlier animation and full trajectories stay there.
