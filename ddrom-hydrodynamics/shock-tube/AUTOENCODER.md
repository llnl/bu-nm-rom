# A conservative autoencoder for a moving shock

Can a nonlinear local representation reduce the oscillations around the Sod shock without smearing the jump? On the 4,096-cell tube, the learned decoder reduced mean excess density variation from 1.332 to 0.00785 compared with hyper-reduced POD. At the final time its shock was 9.0 fine cells wide, close to full DG's 7.7 cells. Both reduced models used 960 unknowns and 720 steps.

![Density and pressure in a moving window centered on the exact shock](results/autoencoder-shock.gif)

## Local manifold

The encoder divides each 128-cell section into ten contiguous groups of 12 or 13 cells and takes their exact averages for density, momentum, and total energy. These 30 coordinates start from the initial condition. The encoder is fixed by conservation. The nonlinear decoder contains the trainable parameters.

For each field in a group, the decoder constructs two profiles with the prescribed average. One is a limited linear slope. The other is a translated sigmoid whose fine-cell integrals match the group mean. Neighboring values bound the two profiles. At a local extremum of the group averages both candidates are constant. A neural network with four inputs, eight tanh units, and a sigmoid output learns the blend. Its 49 parameters are shared across fields, groups, and sections. The four features describe the imbalance between the two neighboring jumps, their combined amplitude, and the two outer jump magnitudes. The decoder accesses up to two neighboring group averages on either side, including across section interfaces.

The training targets are the same 4,128 central-section snapshots from 16 short tubes used for POD. We minimize scaled squared reconstruction error over fine cells with L-BFGS. Four extra tubes from an independent seed supply 1,032 validation snapshots. On those four tubes, relative density reconstruction error was **0.293%** for the autoencoder and **0.794%** for POD. The global Sod trajectory supplies no training examples. For background on autoencoders as reduced trial manifolds, see [Lee and Carlberg](https://arxiv.org/abs/1812.08373).

![Reconstruction of the third section of one held-out local shock tube](results/autoencoder-local.png)

## Global time integration

Encoding a decoded state returns its original group averages. Averaging the DG residual over each group cancels its interior fluxes, leaving only the flux difference at the group boundaries. The solver decodes the two endpoint fine-cell values, applies the same Rusanov flux as full DG, and advances the averages with SSP Runge–Kutta. It evaluates 319 interior group-interface fluxes for 320 groups. The published hyper-reduced POD model evaluates 544 sampled interior faces and 31 section interfaces. The two models therefore have different online work per step.

At 720 steps the autoencoder maintained mass, momentum and energy balance to below 8 × 10⁻¹⁶ at the saved times, including the integrated exterior flux. Minimum saved density and pressure were 0.125 and 0.100. The experiment verifies these properties for the tested trajectory. The decoder constrains individual conserved-field profiles, while pressure is derived from all three fields.

## Shock and timing measurements

All times below are medians of five single-threaded macOS arm64 runs with warm-up and 41 reconstructed outputs. The offline collection of local training data and neural-network fit together took 1.58 s. Timing excludes training, visualization and file I/O.

| Solver | Steps | Mean density ringing | Final shock width (fine cells) | Final density error vs. exact | Online time |
|---|---:|---:|---:|---:|---:|
| Full DG | 2,160 | <0.000001 | 7.66 | 0.470% | 0.356 s |
| Hyper-reduced POD | 720 | 1.3318 | 14.83 | 0.603% | 0.099 s |
| POD with all interior faces | 720 | 1.4900 | 13.16 | 0.552% | 0.346 s |
| Limited linear reconstruction | 720 | 0.0138 | 23.24 | 0.637% | 0.088 s |
| Best constant blend on training data | 720 | 0.0291 | 18.30 | 0.534% | 0.171 s |
| Learned autoencoder | 720 | **0.00785** | **9.01** | 0.547% | 0.255 s |
| Learned autoencoder, larger step | 240 | 0.0648 | 14.03 | 0.552% | 0.100 s |

**Ringing** is the excess total variation in a window extending 0.035 to each side of the analytic shock. We sum the absolute differences between adjacent cell values, subtract the absolute end-to-end difference, and divide by the exact jump magnitude. A monotone profile gives zero regardless of its width. The table averages the metric at 21 times from 0.1 through 0.2, when the contact is outside the window. **Thickness** is the distance between the 10% and 90% density crossings nearest the exact shock at t = 0.2. The reported domain errors use relative spatial L1 norms against the analytic solution at cell centers.

The fixed controls use the same average encoder, group boundaries, interface flux and stepping as the autoencoder. The limited slope accounts for much of the suppression of oscillations. Learning the blend recovers a sharper front than either fixed control. The best constant blend (weight 0.237) has the smallest global density error among the reduced models in this comparison. The autoencoder has smaller velocity and pressure errors at 720 steps, at 0.735% and 0.369% respectively. The hyper-reduced POD shock midpoint is 0.57 fine cells from its exact position, compared with 1.27 cells for the autoencoder.

## Shallow masked decoder

The original reconstruction uses a fixed averaging encoder and a learned 4 → 8 → 1 gate with tanh hidden units and a sigmoid output. Its 49 parameters select the mixture of two prescribed profiles. The **masked variant** keeps the averaging encoder and replaces the learned blend with a single SiLU hidden layer and a sparse linear output layer for a correction to the limited linear profile.

![Output mask and measured times for the shallow decoder](results/masked-architecture.png)

The design follows the output-mask and subnet principle of Kim, Choi, Widemann and Zohdi. Their 1D Burgers implementation uses a learned shallow encoder, overlapping output-mask blocks, and DEIM residual samples expanded to include neighboring states required by the stencil. A subnet evaluates the requisite outputs and decoder Jacobian rows. [Paper, Sections 3.2 and 4](https://arxiv.org/pdf/2009.11990) · [LLNL training notebook](https://github.com/llnl/NM-ROM/blob/e53a32ca6a20c6c83be135cba763bfade3a2cd8d/notebooks/1DBurgersEqn/test_DEIM/train_NM-ROM_v2_swish.ipynb) · [LLNL sampled solver](https://github.com/llnl/NM-ROM/blob/e53a32ca6a20c6c83be135cba763bfade3a2cd8d/notebooks/1DBurgersEqn/test_DEIM/Test_DEIM_NM-ROM_v2_swish_Using_full.ipynb).

For Sod, conservation determines the sampled rows. The group-averaged DG equations require just the endpoint fine cells at each group interface. The restricted DG residual equals the boundary flux difference on the decoded state. The explicit time integrator advances group means directly.

- **Encoder.** Ten group means per conserved field give 30 coordinates per section. The encoder has zero trainable layers.
- **Decoder.** Each interior fine face within a group owns a block of 16 SiLU units. Four features from a five-average stencil and the face position feed this single hidden layer. The shared trainable arrays have 64 feature weights, 16 position weights, 16 biases and 16 output weights, for 112 parameters. A fixed limited-linear skip and a slope scale supply the physical baseline.
- **Output mask.** Each hidden block contributes with opposite signs to two neighboring fine cells. Every output-weight column sums to zero, preserving its group mean for any trained weights. For a 128-cell section and one field, the mask contains 3,776 connections among 128 × 1,888 possible connections.
- **Subnet.** Full reconstruction activates 118 blocks of 16 units per section and field. Flux evaluation requests the first and last cell of each of the ten groups. Only 20 blocks, or 320 units, feed those 20 outputs. The integrator uses one shared Rusanov flux per interface and reconstructs the full field at the 41 output times.

We fit both input and output weights on the same 16 short tubes using 1,500 mini-batch Adam updates and a fine-cell squared reconstruction objective. Widths of 4, 8, 12 and 16 channels were compared on local development snapshots from seed 3991. The stored model uses 16. On four additional tubes with seed 6102, the masked model had **0.231% density reconstruction error** and the original gate had **0.182%**.

| Global run | Steps | Median online time | Final density error vs. exact | Final shock width (fine cells) | Mean density ringing |
|---|---:|---:|---:|---:|---:|
| Full DG | 2,160 | 0.338 s | 0.470% | 7.66 | <0.000001 |
| Original gate | 720 | 0.255 s | 0.547% | 9.01 | 0.00785 |
| Masked decoder, all hidden units | 720 | 1.525 s | 0.542% | 9.96 | 0.0794 |
| Masked decoder, subnet | 720 | 0.432 s | 0.542% | 9.96 | 0.0794 |
| Masked decoder, subnet | 240 | 0.174 s | 0.609% | 13.66 | 0.0955 |

Using the subnet gave a **3.53×** end-to-end speedup over the same masked network evaluated in full. Their outputs agreed within 2.2 × 10⁻¹¹ across the saved trajectory. The original gate remains faster and produces less ringing at equal time step. The 240-step subnet run is 1.94× faster than full DG with a wider shock. Timings are medians of five warm runs on the same machine. [Measured results](results/masked-comparison.json) · [Weights](results/masked-weights.npz) · [Decoder implementation](masked_decoder.py).

To reproduce the masked comparison using the supplied original gate checkpoint, run `python compare_sparse.py` and `python visualize_sparse.py` in the environment below.

## Reproduce

From this directory in the shock-tube Python environment, run

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python compare_manifolds.py
python visualize_manifold.py
```

The first command trains the decoder, runs the comparisons, and writes the [checkpoint](results/front-autoencoder.npz) and [measurements](results/manifold-comparison.json). The second generates the presentation figures and animation. The solver and fit are in [autoencoder.py](autoencoder.py). The [tests](../../tests/test_shock_autoencoder.py) verify mean preservation, equivalence to averaging the fine DG residual, training on a small problem, and the published global shock thickness and ringing.

To run the saved model directly,

```python
from pathlib import Path
from autoencoder import FrontAutoencoder
from shock_tube import simulate

model = FrontAutoencoder.from_weights(Path("results/front-autoencoder.npz"), tiles=32)
times, conserved_fields, balance = simulate(model, steps=720, frames=41)
```
