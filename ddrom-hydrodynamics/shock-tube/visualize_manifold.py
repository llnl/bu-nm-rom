"""Compare local reconstructions and follow the global shock in its moving frame."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image

from autoencoder import FrontAutoencoder
from benchmark import CASES, FLUX_RANK, RANK, ROOT, SAMPLES, SEED, WIDTH
from compare_manifolds import VAL_SEED, front_metrics
from shock_tube import RIGHT, LocalDG, local_runs, sod_waves, train
from visualize import BACKGROUND, BLUE, GREEN, INK, RED

COLORS = {"full": INK, "pod": RED, "linear": "#7b8499", "autoencoder": GREEN}
LABELS = {
    "full": "Full DG",
    "pod": "POD",
    "linear": "Limited linear",
    "autoencoder": "Autoencoder",
}


def local_view(folder):
    book = train(WIDTH, RANK, FLUX_RANK, CASES, SEED)
    pod = LocalDG(book, 4, SAMPLES)
    ae = FrontAutoencoder.from_weights(folder / "front-autoencoder.npz", 4)
    q = next(q for _, step, q, _ in local_runs(WIDTH, 1, VAL_SEED) if step == WIDTH)
    z = ae.encode(q)
    roi = slice(2 * WIDTH, 3 * WIDTH)
    x = np.arange(WIDTH) + 0.5
    fig = plt.figure(figsize=(12.8, 5.5), facecolor=BACKGROUND)
    fig.text(
        0.054,
        0.905,
        "Reconstructing a shock in an unseen local tube",
        size=22,
        weight="bold",
    )
    fig.text(
        0.055,
        0.824,
        "Validation tube 01   /   Third 128-cell section   /   Local step 128   /   Ten coordinates per conserved field",
        size=13,
    )
    ax = fig.add_axes([0.079, 0.20, 0.49, 0.51])
    ax.plot(x, q[roi, 0], color=INK, lw=3, label="Full DG")
    ax.plot(x, pod.decode(pod.encode(q))[roi, 0], color=RED, lw=1.8, label="POD fit")
    ax.plot(x, ae.decode(z)[roi, 0], color=GREEN, lw=1.8, ls="--", label="AE fit")
    ax.stairs(
        z[2 * RANK : 3 * RANK, 0],
        ae.edges,
        baseline=None,
        color=BLUE,
        lw=1.3,
        ls=":",
        label="Encoded means",
    )
    ax.legend(loc="upper right", fontsize=10, ncol=2, frameon=False)
    ax.set(
        xlabel="Fine cell within section",
        ylabel="Density",
        xlim=(0, 128),
        ylim=(0.15, 0.78),
    )
    ax.set_title("Snapshot and reconstructions", loc="left", weight="bold")
    ax.grid(axis="y", alpha=0.15)
    fig.text(0.625, 0.672, "What the encoder keeps", size=15, weight="bold")
    fig.text(
        0.625,
        0.515,
        "Ten group averages for each of density,\nmomentum and energy. Each average\nis preserved by the decoder.",
        size=13,
        linespacing=1.4,
    )
    fig.text(0.625, 0.405, "What the decoder learns", size=15, weight="bold")
    fig.text(
        0.625,
        0.211,
        "A small network reads neighboring averages\nand blends a limited slope with a translated\nsigmoid. The blend changes as the front\nmoves through the section.",
        size=13,
        linespacing=1.4,
    )
    fig.savefig(folder / "autoencoder-local.png", dpi=125)
    plt.close(fig)


def shock_view(folder):
    with np.load(ROOT / "runs/manifolds.npz") as d:
        x, t = d["x"], d["t"]
        sel = t >= 0.1
        t = t[sel]
        fields = {k: d[k][sel] for k in COLORS}
        variation = {k: d["tv_" + k] for k in COLORS}
    n = len(x)
    _, star, speeds = sod_waves()
    speed = speeds[-1]
    fig = plt.figure(figsize=(13.6, 7.65), dpi=100, facecolor=BACKGROUND)
    fig.text(
        0.051, 0.927, "Following the shock through the Sod tube", size=24, weight="bold"
    )
    fig.text(
        0.052,
        0.867,
        "32 sections   /   30 coordinates per reduced section   /   720 time steps for each reduced model",
        size=14,
    )
    timer = fig.text(0.949, 0.927, "", ha="right", color=GREEN, size=16, weight="bold")
    handles = [
        Line2D(
            [],
            [],
            color=COLORS[k],
            lw=2.6,
            label=LABELS[k],
            ls=":" if k == "linear" else "-",
        )
        for k in COLORS
    ]
    handles.append(Line2D([], [], color=BLUE, lw=1.5, ls="--", label="Exact jump"))
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.045, 0.842),
        ncol=5,
        frameon=False,
        fontsize=12,
    )
    axes = [
        fig.add_axes([0.072, 0.402, 0.402, 0.30]),
        fig.add_axes([0.55, 0.402, 0.402, 0.30]),
    ]
    curves = []
    for j, (ax, field, label) in enumerate(zip(axes, [0, 2], ["Density", "Pressure"])):
        ax.set_title(label, loc="left", weight="bold", size=16)
        ax.set_xlim(-90, 90)
        ax.set_ylim(*[(0.104, 0.286), (0.072, 0.333)][j])
        ax.set_xlabel("Fine cells from exact shock position")
        ax.grid(axis="y", alpha=0.20)
        ax.plot(
            [-90, 0, 0, 90],
            [star[field], star[field], RIGHT[field], RIGHT[field]],
            ls="--",
            color=BLUE,
            lw=1.5,
        )
        for k in COLORS:
            line = ax.plot(
                [], [], lw=2, ls=":" if k == "linear" else "-", color=COLORS[k]
            )[0]
            curves.append((line, k, field))
    ax = fig.add_axes([0.103, 0.094, 0.371, 0.157])
    ax.set_title(
        "Shock thickness at the displayed time", loc="left", weight="bold", size=13
    )
    bars = ax.barh(range(4), [0] * 4, color=list(COLORS.values()), height=0.53)
    ax.set_yticks(range(4), labels=LABELS.values(), fontsize=9)
    ax.invert_yaxis()
    widths = {
        k: np.array([front_metrics(x, field, s)[1] for field, s in zip(a, t)])
        for k, a in fields.items()
    }
    bound = int(np.ceil(max(v.max() for v in widths.values()) / 5) * 5)
    ax.set(xlim=(0, bound + 4), xlabel="10–90% density rise in fine cells")
    nums = [ax.text(0, i, "", va="center", fontsize=9) for i in range(4)]
    bx = fig.add_axes([0.55, 0.094, 0.402, 0.157])
    bx.set_title(
        "Extra variation in the density profile", loc="left", weight="bold", size=13
    )
    for k in ["pod", "autoencoder", "linear"]:
        bx.plot(
            t,
            variation[k][:, 0],
            color=COLORS[k],
            lw=2,
            ls=":" if k == "linear" else "-",
        )
    cursor = bx.axvline(t[0], color=INK, lw=1)
    bx.set(
        xlim=(t[0], t[-1]),
        ylim=(-0.06, max(variation["pod"][:, 0]) * 1.05),
        xlabel="Time",
    )
    bx.grid(axis="y", alpha=0.18)
    images = []
    for i, s in enumerate(t):
        rel = n * (x - (0.5 + s * speed))
        window = abs(rel) < 92
        for ln, key, col in curves:
            ln.set_data(rel[window], fields[key][i, window, col])
        for k, bar, num in zip(COLORS, bars, nums):
            w = widths[k][i]
            bar.set_width(w)
            num.set_x(w + 0.35)
            num.set_text(f"{w:.1f}")
        cursor.set_xdata([s, s])
        timer.set_text(f"t = {s:.3f}")
        fig.canvas.draw()
        image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        if i == len(t) - 1:
            image.save(folder / "autoencoder-shock.png")
        images.append(
            image.resize((1088, 612), Image.Resampling.LANCZOS).quantize(
                242, dither=Image.Dither.NONE
            )
        )
    images[0].save(
        folder / "autoencoder-shock.gif",
        save_all=True,
        append_images=images[1:],
        duration=[260] * (len(t) - 1) + [1200],
        loop=0,
        disposal=2,
    )
    plt.close(fig)


if __name__ == "__main__":
    directory = ROOT / "results"
    local_view(directory)
    shock_view(directory)
