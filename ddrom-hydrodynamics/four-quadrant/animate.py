"""Animate the actual retained local data and the independently integrated global fields."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from local_models import WIDTH
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parent
INK = "#233544"
ACCENT = "#00bfa5"
COLORS = ["#28394a", "#b45b12", "#287b90", "#8c407c"]
LABELS = ["Full DG", "POD DD-FEM", "Tanh AE", "Rational AE"]
KEYS = ["full_dg", "pod_4dt", "tanh_4dt", "rational_4dt"]


def save_frames(fig, count, draw, basename, millis):
    images = []
    for i in range(count):
        draw(i)
        fig.canvas.draw()
        images.append(
            Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        )
    results = ROOT / "results"
    images[-1].save(results / (basename + ".png"))
    images[0].save(
        results / (basename + ".gif"),
        save_all=True,
        append_images=images[1:],
        duration=[millis] * (count - 1) + [1000],
        loop=0,
        optimize=False,
        disposal=1,
    )
    plt.close(fig)


def local():
    with np.load(ROOT / "runs/local.npz") as f:
        data = {k: f[k] for k in f.files}
    # The second through fourth columns show the identical central training crop.
    dg = data["fields"][..., 0]
    patches = [dg] + [
        data[k][:, :, WIDTH : 3 * WIDTH, WIDTH : 3 * WIDTH, 0]
        for k in ("fields", "pod", "tanh", "rational")
    ]
    fig, axes = plt.subplots(2, 5, figsize=(12.1, 5.8), dpi=95)
    fig.subplots_adjust(
        left=0.072, right=0.88, bottom=0.10, top=0.78, wspace=0.17, hspace=0.40
    )
    fig.text(
        0.05,
        0.947,
        "How one local element is trained",
        size=19,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.05,
        0.897,
        "Two of 64 training simulations. The green box supplies four 16 × 16 tiles at each saved time.",
        size=10,
    )
    titles = [
        "Padded 64 × 64 patch",
        "Retained DG data",
        "POD",
        "Tanh autoencoder",
        "Rational autoencoder",
    ]
    ims, clocks = [], []
    for row, name in enumerate(["Oblique shock", "Intersecting shocks"]):
        for col, ax in enumerate(axes[row]):
            im = ax.imshow(
                patches[col][row, 0],
                origin="lower",
                vmin=dg.min(),
                vmax=dg.max(),
                extent=(0, 1, 0, 1),
                cmap="magma",
                interpolation="nearest",
            )
            ims.append(im)
            ax.set(xticks=[], yticks=[])
            if row == 0:
                ax.set_title(titles[col], fontsize=11, pad=7)
            if col == 0:
                ax.add_patch(
                    Rectangle(
                        (0.25, 0.25), 0.5, 0.5, fill=False, edgecolor=ACCENT, lw=1.6
                    )
                )
                ax.set_ylabel(name, weight="bold", fontsize=9)
                clocks.append(
                    ax.text(
                        0.03,
                        0.035,
                        "",
                        color="white",
                        fontsize=8,
                        transform=ax.transAxes,
                        bbox={
                            "boxstyle": "round,pad=.2",
                            "facecolor": INK,
                            "edgecolor": "none",
                            "alpha": 0.85,
                        },
                    )
                )
            else:
                ax.axhline(0.5, color=ACCENT, lw=0.8, alpha=0.85)
                ax.axvline(0.5, color=ACCENT, lw=0.8, alpha=0.85)
    cax = fig.add_axes([0.91, 0.26, 0.012, 0.39])
    fig.colorbar(ims[0], cax=cax, label="Density")
    footer = fig.text(0.075, 0.037, "", color=INK, size=10)

    def draw(i):
        for row in range(2):
            for col in range(len(patches)):
                ims[len(patches) * row + col].set_data(patches[col][row, i])
            clocks[row].set_text(f"t = {data['times'][row, i]:.4f}")
        footer.set_text(
            f"Snapshot {i + 1:02d} / {dg.shape[1]}      ·      One tile encoder retains 16 subcell averages per conserved field."
        )

    save_frames(fig, dg.shape[1], draw, "local-training", 230)


def gradient(rho):
    dy, dx = np.gradient(rho, rho.shape[0] ** -1)
    return np.log1p(np.hypot(dx, dy))


def global_results():
    with np.load(ROOT / "runs/global.npz") as f:
        fields = [f[k] for k in KEYS]
        times, ref = f["times"], f["reference_final"]
    report = json.loads((ROOT / "results/benchmark.json").read_text())
    n = fields[0].shape[-1]
    x = (np.arange(n) + 0.5) / n
    row = int(0.92 * n)
    yr = x[row]
    fig = plt.figure(figsize=(12.5, 6.7), dpi=95)
    gs = fig.add_gridspec(
        2,
        8,
        left=0.07,
        right=0.895,
        bottom=0.10,
        top=0.79,
        height_ratios=[1.5, 1],
        wspace=0.72,
        hspace=0.57,
    )
    axes = [fig.add_subplot(gs[0, 2 * j : 2 * j + 2]) for j in range(4)]
    cut, error = fig.add_subplot(gs[1, :4]), fig.add_subplot(gs[1, 4:])
    fig.text(
        0.05,
        0.95,
        "Four shocks on the assembled domain",
        size=19,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.05,
        0.905,
        f"Configuration 3   ·   {n} × {n} fine cells   ·   8 × 8 reusable tiles   ·   lines in the maps mark tile edges",
        size=10,
    )
    clock = fig.text(0.05, 0.854, "", color=INK, size=11, weight="bold")
    ims = []
    for j, ax in enumerate(axes):
        im = ax.imshow(
            gradient(fields[j][0]),
            origin="lower",
            extent=(0, 1, 0, 1),
            cmap="cividis",
            vmin=0,
            vmax=4.2,
            interpolation="nearest",
        )
        ims.append(im)
        for h in np.arange(WIDTH, n, WIDTH) / n:
            ax.axvline(h, color="white", lw=0.48, alpha=0.3)
            ax.axhline(h, color="white", lw=0.48, alpha=0.3)
        ax.plot([0.16, 0.51], [yr, yr], color="#ff997b", lw=1.4, ls="--")
        ax.set(
            xticks=[0, 0.5, 1],
            yticks=[0, 0.5, 1],
            xlabel="x",
            ylabel="y" if j == 0 else "",
        )
        ax.tick_params(labelsize=8, pad=2)
        ax.set_title(
            f"{LABELS[j]}   ·   {report['methods'][KEYS[j]]['steps']} steps",
            fontsize=10,
            pad=5,
        )
    cax = fig.add_axes([0.91, 0.515, 0.012, 0.22])
    fig.colorbar(ims[0], cax=cax, label="log(1 + |∇ρ|)")
    cut.set(
        xlim=(0.16, 0.51),
        ylim=(0.43, 1.61),
        xlabel="x",
        ylabel="Density",
        title=f"Shock profile at y = {yr:.3f}  (dashed segment)",
    )
    lines = [
        cut.plot([], [], color=c, ls=s, lw=1.7, label=l)[0]
        for c, s, l in zip(COLORS, ["-", "--", "-.", (0, (5, 1, 1, 1))], LABELS)
    ]
    (ref_line,) = cut.plot(
        [], [], color="#666", ls=":", lw=1.4, label="256² DG at final time"
    )
    cut.legend(fontsize=7, loc="upper left", ncols=2)
    err = [
        100 * np.abs(q - fields[0]).sum(axis=(1, 2)) / fields[0].sum(axis=(1, 2))
        for q in fields[1:]
    ]
    error.set(
        xlim=(0, times[-1]),
        ylim=(0, max(e.max() for e in err) * 1.16),
        xlabel="Time",
        ylabel="Relative L¹ error (%)",
        title="Domain-wide density error against full DG",
    )
    traces = [
        error.plot([], [], color=c, lw=2, label=l)[0]
        for c, l in zip(COLORS[1:], LABELS[1:])
    ]
    error.legend(fontsize=7, loc="upper left")
    for ax in (cut, error):
        ax.grid(alpha=0.19)
        ax.tick_params(labelsize=8)
        ax.title.set_fontsize(10)

    def draw(i):
        clock.set_text(f"t = {times[i]:.3f}")
        for j, im in enumerate(ims):
            im.set_data(gradient(fields[j][i]))
            lines[j].set_data(x, fields[j][i, row])
        if i == len(times) - 1:
            ref_line.set_data(x, ref[row])
        else:
            ref_line.set_data([], [])
        for trace, y in zip(traces, err):
            trace.set_data(times[: i + 1], y[: i + 1])

    save_frames(fig, len(times), draw, "global-comparison", 125)


def convergence():
    report = json.loads((ROOT / "results/training.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), dpi=115, sharey=True)
    fig.subplots_adjust(left=0.095, right=0.98, top=0.72, bottom=0.15, wspace=0.13)
    fig.text(
        0.055, 0.91, "Training the shallow sparse autoencoders", size=17, weight="bold"
    )
    fig.text(
        0.055,
        0.82,
        "Three initializations per activation. Points mark the checkpoint chosen on held-out local simulations.",
        size=10,
    )
    for ax, (name, data), color in zip(axes, report["methods"].items(), COLORS[2:]):
        for record in data["starts"]:
            x, train, val, _ = np.array(record["history"]).T
            selected = record["seed"] == data["selected_seed"]
            ax.plot(
                x,
                val,
                color=color if selected else "#b6bdc4",
                lw=1.8 if selected else 0.9,
                label="Validation" if selected else None,
                zorder=3 if selected else 1,
            )
            if selected:
                ax.plot(x, train, color=INK, ls="--", lw=1.0, label="Training monitor")
                ax.scatter(
                    record["best_step"],
                    record["best_validation"],
                    s=38,
                    color=color,
                    zorder=5,
                )
        ax.set(xlabel="Adam updates", title=name.capitalize(), yscale="log")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Relative reconstruction RMSE")
    fig.savefig(ROOT / "results/training-convergence.png")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": INK,
            "axes.labelcolor": INK,
        }
    )
    local()
    global_results()
    convergence()
