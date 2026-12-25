"""Replay the periodic donor and both frozen DD-FEMs to animate the README."""

from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix, hstack
import skfem as fe
from threadpoolctl import threadpool_limits

from fem import RectangularModalFEM, periodic_lift
from score import Mesh, local_functions
from solve import HERE, prepare_reduced, reduced_frames
from tiles import LocalTile


TIMES = np.linspace(0., 6., 31)
FAMILIES = {"pod": "POD", "autoencoder": "Autoencoder"}
TRAINING = {60: HERE / "fixtures/summary.json", 36: HERE / "fixtures/pareto/e4585fc4f8f2/summary.json"}
INK, TEAL, MUTED = "#142e3b", "#006a65", "#405863"
GOLD, EDGE = "#ffb000", "#773700"


def donor():
    """Illustrate the recorded train_00 parameters with a fresh unit-square solve."""
    data = json.loads(TRAINING[60].read_text())
    p = data["parents"][0]["initial_condition"]
    n = data["transfer"]["source_n"]
    fem = RectangularModalFEM(n, n, .0002, Lx=1.)

    def u(x, y):
        return np.tanh(np.cos(2 * np.pi * (y + p["shift"])) / (2 * np.pi * p["delta"]))

    def v(x, y):
        angle = 2 * np.pi * x
        return p["amplitude"] * (np.sin(angle + p["phase"])
                                 + p["harmonic2"] * np.sin(2 * angle + p["phase2"])
                                 + p["harmonic3"] * np.sin(3 * angle + p["phase3"]))

    initial = fem.project(u, v)
    for _, velocity, _ in fem.saved_states(initial, round(TIMES[-1] / fem.dt), round(TIMES[1] / fem.dt)):
        yield velocity


def rollout(width, family, n):
    if n == 36:
        ledger = json.loads((HERE / "results/repeat_configurations.json").read_text())
        case_id = {"pod": "pod_n36_m6_r24_k48_s2", "autoencoder": "ae_n36_m6_r24_tanh_w4_k48_s2"}
        case = ledger["domains"][f"1x{width}"]["cases"][case_id[family]]
        artifact = HERE / case["artifact"]
        rank, dt, stride = case["learned_coordinates"], case["dt"], case["stride"]
    else:
        artifact = HERE / "fixtures" / ("basis.npz" if family == "pod" else "model.npz")
        rank, dt, stride = 40, .05 / 96, 3
    is_pod = family == "pod"
    args = SimpleNamespace(width=width, dt=dt, stride=stride,
                           basis=artifact if is_pod else None, rank=rank if is_pod else None,
                           model=None if is_pod else artifact)
    model, fem, origin, reconstruct, stepper, meta = prepare_reduced(args)
    if (fem.ny, model.tile.m, model.r) != (n, 6, rank + 3):
        raise ValueError("Checkpoint and displayed mesh or rank disagree")
    frames = reduced_frames(model, fem, origin, reconstruct, stepper, meta["diagnostics"],
                            round(TIMES[-1] / dt), round(TIMES[1] / dt))
    for step, velocity, _, checks in frames:
        if (not np.isfinite(velocity).all() or checks["periodic_velocity_jump"] > 1e-12
                or checks["weak_divergence_linf"] > 1e-9):
            raise ArithmeticError(f"Invalid {family} field at t={step * dt}")
        yield velocity


def sample_p2(n, width, x, y, *, curl):
    """Evaluate a periodic P2 field or its curl on the tensor product of x and y."""
    grid = fe.MeshTri.init_tensor(np.arange(width * n + 1) / n, np.arange(n + 1) / n)
    basis = fe.Basis(grid, fe.ElementTriP2())
    mesh = Mesh.load(width, n, grid.p, grid.t, basis.doflocs, basis.element_dofs)
    lift = periodic_lift(basis, 2 * n * width, 2 * n, width, 1)
    xy = np.array(np.meshgrid(x, y)).reshape(2, -1)
    ix, iy = np.floor(n * xy).astype(int)
    upper = (n * xy[1] - iy > n * xy[0] - ix).astype(int)
    elements = mesh.cells[ix, iy, upper]
    values, dx, dy = local_functions(mesh, elements, xy[:, :, None])
    nodes = lift.indices[basis.element_dofs[:, elements].T]

    def matrix(weights):
        offsets = np.arange(0, nodes.size + 1, basis.Nbfun)
        return csr_matrix((weights.ravel(), nodes.ravel(), offsets), shape=(nodes.shape[0], lift.shape[1]))

    return hstack((-matrix(dy), matrix(dx)), format="csr") if curl else matrix(values)


def vorticity(frames, n, width, pixels):
    centers = (np.arange(pixels * width) + .5) / pixels
    operator = sample_p2(n, width, centers, centers[:pixels], curl=True)
    data = np.empty((len(TIMES), pixels, width * pixels), dtype=np.float32)
    for out, velocity in zip(data, frames, strict=True):
        out[:] = (operator @ velocity.ravel()).reshape(out.shape)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite vorticity in replay")
    return data


def training_crop(frames, n):
    """Transfer the velocity increment onto the highlighted tile and strip its lift."""
    tile = LocalTile(6, n)
    side = 2 * tile.m
    nodes = np.arange(side + 1) / (2 * n)
    left, bottom = .5 - tile.m / n, (tile.nt // 4) / tile.nt
    transfer = sample_p2(128, 1, left + nodes, bottom + nodes, curl=False)
    local = np.stack([(transfer @ (field - frames[0]).T).T.ravel() for field in frames])
    interior = np.zeros_like(local)
    interior[:, tile.interior] = tile.residual(local)
    # The boundary vanishes, so the opposite edges can share the same zero nodes.
    cropped = interior.reshape(len(frames), 2, side + 1, side + 1)[:, :, :-1, :-1]
    return vorticity(cropped, tile.m, 1, 144) * tile.nt, (left, bottom, 1 / tile.nt)


def render(output, n, local, crop, extent, fields):
    """Show the same physical time in the donor, assembled meshes and both solves."""
    tiles = n // 6
    rank = 40 if n == 60 else 24
    width, height = 1080, 912
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100, facecolor="white")
    images = []

    def label(x, y, text, size=11, color=INK, bold=False, align="left"):
        return fig.text(x / width, 1 - y / height, text, fontsize=size, color=color,
                        weight="bold" if bold else "normal", va="center", ha=align)

    def panel(x, y, w, h, data, *, opacity=1.):
        ax = fig.add_axes([x / width, 1 - (y + h) / height, w / width, h / height])
        artist = ax.imshow(data[0], extent=(0, w / h, 0, 1), origin="lower", cmap="RdBu_r",
                           vmin=-35, vmax=35, interpolation="nearest", alpha=opacity)
        images.append((artist, data))
        ax.set(xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_color("#91a9b2")
        return ax

    label(24, 27, f"Kelvin–Helmholtz flow   ·   {n} cells per unit length", 17, bold=True)
    clock = label(1056, 27, "", 16, TEAL, True, "right")
    progress = fig.add_axes([24 / width, 1 - 51 / height, 1032 / width, 4 / height])
    progress.set(xlim=(0, 6), ylim=(0, 1))
    progress.axis("off")
    progress.axhspan(0, 1, color="#d6e6e5")
    bar = progress.barh(.5, 0, height=1, color=TEAL)[0]

    label(24, 78, "Local training", 14, TEAL, True)
    label(24, 108, "1 × 1 periodic donor", bold=True)
    label(235, 108, "6 × 6 cell crop", bold=True)
    donor_ax = panel(24, 126, 170, 170, local)
    left, bottom, side = extent
    donor_ax.add_patch(Rectangle((left, bottom), side, side, ec=GOLD, fc="none", lw=2))
    label(213, 209, "→", 17, EDGE, True, "center")
    crop_ax = panel(235, 126, 170, 170, crop)
    for spine in crop_ax.spines.values():
        spine.set(color=GOLD, linewidth=2)
    for v in np.arange(1, 6) / 6:
        crop_ax.axhline(v, lw=.4, color=INK, alpha=.35)
        crop_ax.axvline(v, lw=.4, color=INK, alpha=.35)
    label(24, 316, "128 × 128 FEM", color=MUTED)
    label(235, 316, "Curl of tile increment", color=MUTED)
    count = json.loads(TRAINING[n].read_text())["training_rows"]
    label(24, 343, f"8 donors   ·   {count:,} velocity snapshots", bold=True)

    label(451, 78, "Periodic assembly", 14, TEAL, True)
    for length, y in [(4, 126), (8, 242)]:
        label(451, y - 18, f"1 × {length}   ·   {tiles} × {tiles * length} tiles", bold=True)
        grid = panel(451, y, 75 * length, 75, fields[length, "autoencoder"], opacity=.38)
        grid.vlines(np.arange(1, tiles * length) / tiles, 0, 1, lw=.42, color=MUTED, alpha=.72)
        grid.hlines(np.arange(1, tiles) / tiles, 0, length, lw=.42, color=MUTED, alpha=.72)
        grid.add_patch(Rectangle((left, bottom), side, side, color=GOLD, zorder=3))
        grid.plot([left + side] * 2, [bottom, bottom + side], lw=2, color=EDGE, zorder=4)
    label(773, 136, f"Tile size   1/{tiles} × 1/{tiles}", bold=True)
    label(773, 163, f"{rank} learned + 3 analytic modes", color=MUTED)
    label(773, 190, "Frozen POD and AE models", color=MUTED)
    label(451, 343, "Shared edge at x = 0.5   ·   P₂ velocity and P₁ pressure traces", 10.7, EDGE)

    label(24, 386, "Global solve   ·   Vorticity from the reconstructed velocity", 13, TEAL, True)
    scale = fig.add_axes([800 / width, 1 - 391 / height, 210 / width, 11 / height])
    scale.imshow(np.linspace(-35, 35, 256)[None, :], cmap="RdBu_r", aspect="auto")
    scale.axis("off")
    label(789, 386, "−35", 10, MUTED, align="right")
    label(1020, 386, "+35", 10, MUTED)

    for i, (family, name) in enumerate(FAMILIES.items()):
        x = 24 + i * 526
        label(x, 419, f"1 × 4   ·   {name} DD-FEM   ·   {n} × {4*n} cells", bold=True)
        panel(x, 435, 504, 126, fields[4, family])
        y = 600 + i * 162
        label(24, y - 16, f"1 × 8   ·   {name} DD-FEM   ·   {n} × {8*n} cells", bold=True)
        panel(24, y, 1032, 129, fields[8, family])

    # Use one palette throughout to keep the field scale stable between frames.
    colors = list(plt.get_cmap("RdBu_r")(np.linspace(0, 1, 81))[:, :3])
    for color in (INK, MUTED, TEAL, EDGE, GOLD):
        colors.extend(np.linspace(matplotlib.colors.to_rgb(color), (1, 1, 1), 9))
    palette = Image.new("P", (1, 1))
    palette.putpalette(np.rint(np.array(colors) * 255).astype(np.uint8).tobytes())
    frames = []
    for index, time in enumerate(TIMES):
        for artist, data in images:
            artist.set_data(data[index])
        clock.set_text(f"t = {time:.1f} / 6.0")
        bar.set_width(time)
        fig.canvas.draw()
        frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
        frames.append(frame.quantize(palette=palette, dither=Image.Dither.NONE))
    plt.close(fig)
    frames[0].save(output, save_all=True, append_images=frames[1:], loop=0,
                   duration=[550] + [180] * (len(frames) - 2) + [1600])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        training = np.stack(list(donor()))
        local = vorticity(training, 128, 1, 176)
        for n, filename in [(60, "workflow.gif"), (36, "workflow_fast.gif")]:
            crop, extent = training_crop(training, n)
            fields = {}
            for length in (4, 8):
                for family in FAMILIES:
                    print(f"{n} cells per unit, width {length}, {family}", flush=True)
                    frames = rollout(length, family, n)
                    fields[length, family] = vorticity(frames, n, length, 128)
            render(args.output_dir / filename, n, local, crop, extent, fields)


if __name__ == "__main__":
    main()
