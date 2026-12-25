"""Visualize the sampled local trajectories and their reuse in the global Sod solve."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from benchmark import ROOT
from shock_tube import conserved, faces, local_runs, primitive
from visualize import BACKGROUND, BLUE, GRAY, GREEN, INK, RED

TEAL_WASH = "#daeee7"
ORANGE_WASH = "#fff0de"
AMBER = "#9d5110"
EXAMPLE_CASE = 0
CROP_SECTION = 1  # zero-based, the second section of the local tube
INTERFACE = 23  # between sections 23 and 24 of the benchmark tube


def load_training(measurements):
    """Replay the benchmark seed and retain every saved density profile for display."""
    cases, width = measurements["training_cases"], measurements["width"]
    steps = np.arange(0, 4 * width + 1, 4)
    density = np.empty((cases, len(steps), 4 * width))
    pressures = np.empty((cases, 2))

    for case, step, state, _ in local_runs(width, cases, measurements["training_seed"]):
        density[case, step // 4] = state[:, 0]
        if step == 0:
            pressures[case] = primitive(state[[0, -1]])[:, 2]
    if 2 * cases * len(steps) != measurements["snapshots"]:
        raise ValueError("Snapshot count differs from the benchmark")
    return steps, density, pressures


def gallery(steps, density, pressures, destination):
    fig, axs = plt.subplots(4, 4, figsize=(14.4, 9), facecolor=BACKGROUND)
    fig.subplots_adjust(
        left=0.072, right=0.87, top=0.825, bottom=0.13, hspace=0.68, wspace=0.13
    )
    fig.text(
        0.043, 0.934, "The 16 local shock-tube simulations", size=25, weight="bold"
    )
    fig.text(
        0.044,
        0.882,
        "Each panel shows density in one 512-cell tube. The white dashed lines enclose the two sections saved for training.",
        size=14,
    )
    low, high = density.min(), density.max()
    width = density.shape[-1] // 4
    for j, (ax, values) in enumerate(zip(axs.flat, density, strict=True)):
        im = ax.imshow(
            values,
            extent=(0, 4, -2, steps[-1] + 2),
            origin="lower",
            aspect="auto",
            vmin=low,
            vmax=high,
            cmap="viridis",
            interpolation="nearest",
        )
        for edge in (1, 3):
            ax.axvline(edge, ls="--", color="white", lw=1.4)
        ax.axvline(2, color="white", lw=0.65, alpha=0.7)
        ax.set(
            xlim=(0, 4),
            ylim=(0, steps[-1]),
            xticks=[0, 1, 2, 3, 4],
            yticks=[0, steps[-1]],
        )
        ax.tick_params(
            length=2, labelsize=10, labelleft=j % 4 == 0, labelbottom=j // 4 == 3
        )
        p_left, p_right = pressures[j]
        ax.set_title(
            f"Run {j + 1:02d}     pL {p_left:.2f}   /   pR {p_right:.2f}",
            loc="left",
            fontsize=12,
            pad=4,
        )
    cb = fig.colorbar(im, cax=fig.add_axes([0.90, 0.265, 0.014, 0.42]))
    cb.set_label("Density", fontsize=13)
    fig.text(0.027, 0.475, "Local time step", rotation=90, ha="center", size=13)
    fig.text(0.47, 0.078, "Position in section lengths", ha="center", size=13)
    fig.text(
        0.044,
        0.025,
        f"Each saved section has {width} cells. Pressures above the panels are the initial left and right values.",
        size=12,
        color=GRAY,
    )
    fig.savefig(destination, dpi=125)
    plt.close(fig)


def heading(fig, x, y, title, detail):
    fig.text(x, y, title, size=17, weight="bold")
    fig.text(x, y - 0.037, detail, size=12.4, color=GRAY)


def render_workflow(data, m, steps, train_density, folder):
    width = m["width"]
    tiles = m["tiles"]
    basis = data["basis"]
    ids = data["ids"]
    t = data["t"]
    global_full = data["full"][:, :, 0]
    reduced = data["reduced"]
    global_dd = reduced[:, :, 0]
    section_x = (np.arange(width) + 0.5) / width
    train_x = (np.arange(4 * width) + 0.5) / width
    global_x = data["x"] * tiles
    crop = slice(CROP_SECTION * width, (CROP_SECTION + 1) * width)
    raw = train_density[EXAMPLE_CASE, :, crop]
    fitted = (raw @ basis) @ basis.T
    zoom = slice((INTERFACE - 1) * width, (INTERFACE + 1) * width)
    # Use the two reconstructed states on each side, as in LocalDG.rhs.
    adjacent = conserved(reduced[:, INTERFACE * width - 1 : INTERFACE * width + 1])
    mass_flux = np.array([faces(pair)[1, 0] for pair in adjacent])
    local_shown = np.unique(np.rint(np.linspace(0, len(steps) - 1, 25)).astype(int))
    plan = [(int(i), 0, True) for i in local_shown] + [
        (len(steps) - 1, i, False) for i in range(len(t))
    ]
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor=BACKGROUND)
    fig.text(
        0.041,
        0.939,
        "From local shock tubes to the global Sod solution",
        size=27,
        weight="bold",
    )
    fig.text(
        0.043,
        0.889,
        "16 short tubes supply 4,128 local snapshots. The global Sod tube is 8× longer than each training tube.",
        size=15,
    )
    stage = fig.text(0.955, 0.943, "", size=13, ha="right", weight="bold", color=GREEN)
    heading(
        fig,
        0.064,
        0.803,
        "Collect two sections from each short tube",
        "Run 01 of 16. Shading marks both retained sections.",
    )
    heading(
        fig,
        0.572,
        0.803,
        "Represent one section with ten modes",
        "One constant and nine POD modes represent each conserved field.",
    )
    heading(
        fig,
        0.064,
        0.416,
        "Reuse the basis across 32 sections",
        "Each section evolves its own 30 coefficients. Vertical lines mark interfaces.",
    )
    heading(
        fig,
        0.572,
        0.416,
        "Follow the shock across one interface",
        "Neighbors use the same face flux with opposite signs.",
    )
    train = fig.add_axes([0.073, 0.535, 0.395, 0.174])
    fit = fig.add_axes([0.582, 0.535, 0.372, 0.174])
    global_ax = fig.add_axes([0.073, 0.147, 0.395, 0.174])
    zoom_ax = fig.add_axes([0.582, 0.147, 0.372, 0.174])
    for ax in (train, fit, global_ax, zoom_ax):
        ax.set_facecolor("white")
        ax.grid(axis="y", alpha=0.15)
        ax.set_ylabel("Density")
        ax.tick_params(labelsize=11)
    train.set(xlim=(0, 4), ylim=(0.09, 1.13), xticks=np.arange(5))
    train.axvspan(1, 3, color=TEAL_WASH)
    train.axvspan(CROP_SECTION, CROP_SECTION + 1, color="#aad4c5")
    for edge in (1, 2, 3):
        train.axvline(edge, color=GREEN, lw=1, alpha=0.6)
    train.text(
        1.5,
        0.98,
        "Selected section →",
        transform=train.get_xaxis_transform(),
        ha="center",
        va="top",
        size=10,
        color=INK,
    )
    train_line = train.plot([], [], lw=2.6, color=INK)[0]
    train.set_xlabel("Position in section lengths")
    training_clock = train.text(
        0.98, 0.96, "", transform=train.transAxes, ha="right", va="top", size=11
    )
    fit.set(xlim=(0, 1), ylim=(0.09, 1.15), xticks=[0, 0.25, 0.50, 0.75, 1])
    raw_line = fit.plot([], [], lw=3.8, color=INK, label="Retained density")[0]
    fit_line = fit.plot([], [], lw=1.8, color=RED, ls="--", label="10-mode fit")[0]
    fit.legend(loc="upper center", ncol=2, fontsize=10, framealpha=0.92, borderpad=0.18)
    fit.set_xlabel("Position within the selected section")
    fit.plot(
        (ids + 1) / width,
        np.full(len(ids), 0.045),
        "|",
        transform=fit.get_xaxis_transform(),
        ms=11,
        color=GREEN,
    )
    fit.text(
        0.99,
        0.13,
        "17 interior flux samples",
        transform=fit.transAxes,
        ha="right",
        size=10,
        color=GREEN,
    )
    global_ax.set(
        xlim=(0, tiles),
        ylim=(0.05, 1.12),
        xticks=np.arange(0, tiles + 1, 4),
        xlabel="Position in section lengths",
    )
    for boundary in range(1, tiles):
        global_ax.axvline(boundary, color="#95aeb7", lw=0.65, alpha=0.7)
    global_ax.axvspan(INTERFACE - 1, INTERFACE + 1, color=ORANGE_WASH)
    global_ax.axvline(INTERFACE, color=AMBER, ls=":", lw=1.6)
    global_ax.plot([0, 4], [0.16, 0.16], color=GREEN, lw=2, marker="|", ms=8)
    global_ax.text(0.1, 0.21, "1 training tube", color=GREEN, size=10)
    global_lines = [
        global_ax.plot([], [], color=BLUE, lw=3.5, label="Full DG")[0],
        global_ax.plot([], [], color=RED, lw=1.7, ls="--", label="DD-FEM")[0],
    ]
    global_ax.legend(
        loc="upper right", fontsize=10, ncol=2, framealpha=0.92, borderpad=0.18
    )
    zoom_ax.set(
        xlim=(INTERFACE - 1, INTERFACE + 1),
        ylim=(0.075, 0.475),
        xticks=[INTERFACE - 1, INTERFACE, INTERFACE + 1],
        xlabel="Position in section lengths",
    )
    zoom_ax.axvspan(INTERFACE - 1, INTERFACE, color=ORANGE_WASH)
    zoom_ax.axvline(INTERFACE, color=AMBER, ls=":", lw=2)
    for n in [INTERFACE, INTERFACE + 1]:
        zoom_ax.text(
            n - 0.5,
            0.96,
            f"Section {n}",
            ha="center",
            va="top",
            transform=zoom_ax.get_xaxis_transform(),
            size=11,
            color=AMBER,
        )
    zoom_lines = [
        zoom_ax.plot([], [], color=BLUE, lw=3.5)[0],
        zoom_ax.plot([], [], color=RED, lw=1.8, ls="--")[0],
    ]
    flux_readout = fig.text(0.572, 0.053, "", size=12, color=AMBER, weight="bold")
    time_readout = fig.text(0.064, 0.053, "", size=12, color=GREEN, weight="bold")
    images = []
    durations = []
    for local_i, global_i, training in plan:
        training_clock.set_text(f"Step {steps[local_i]}")
        train_line.set_data(train_x, train_density[EXAMPLE_CASE, local_i])
        raw_line.set_data(section_x, raw[local_i])
        fit_line.set_data(section_x, fitted[local_i])
        stage.set_text("Local training" if training else "Global prediction")
        for line, value in zip(global_lines, [global_full, global_dd]):
            line.set_data(global_x, value[global_i])
        for line, value in zip(zoom_lines, [global_full, global_dd]):
            line.set_data(global_x[zoom], value[global_i, zoom])
        time_readout.set_text(
            "Global initial condition"
            if training
            else f"Global time {t[global_i]:.3f}   ·   960 reduced unknowns"
        )
        value = mass_flux[global_i]
        flux_readout.set_text(
            f"Section 23   {(-value if abs(value) > 0.0005 else 0):+.3f}     /     Section 24   {(value if abs(value) > 0.0005 else 0):+.3f}     (mass per unit time)"
        )
        fig.canvas.draw()
        im = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        if not training and global_i == int(np.argmin(abs(t - 0.125))):
            im.save(folder / "local-to-global.png")
        images.append(
            im.resize((1280, 720), Image.Resampling.LANCZOS).quantize(
                240, dither=Image.Dither.NONE
            )
        )
        durations.append(180 if training else 150)
    durations[0] = 900
    durations[len(local_shown) - 1] = 1000
    durations[-1] = 1400
    images[0].save(
        folder / "local-to-global.gif",
        save_all=True,
        append_images=images[1:],
        duration=durations,
        disposal=2,
        loop=0,
    )
    plt.close(fig)


if __name__ == "__main__":
    folder = ROOT / "results"
    measurements = json.loads((folder / "benchmark.json").read_text())
    steps, density, pressures = load_training(measurements)
    gallery(steps, density, pressures, folder / "training-cases.png")
    with np.load(ROOT / "runs/fields.npz") as data:
        render_workflow(data, measurements, steps, density, folder)
