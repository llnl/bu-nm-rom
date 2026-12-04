"""Animate the 25.6 km wall test after wall.py. Requires ffmpeg."""

import json
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from density import here

base = here / "wall_output"
optimized = "--optimized" in sys.argv
out = base / "optimized" if optimized else base
data = json.loads((out / "wall.json").read_text())
test = data["tests"][1]
hit = test["reference_impact_s"]
tr = [np.load(here / f"training{j}.npy", mmap_mode="r") for j in range(2)]
ref = np.load(base / "ref512.npy", mmap_mode="r")
rom = np.load(out / "rom512.npy", mmap_mode="r")
t, err, local, hr, ha, _, _ = np.loadtxt(
    out / "history512.csv", delimiter=",", skiprows=1
).T
navy = "#102e46"
teal = "#007875"
orange = "#be4916"
blue = "#235fb3"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": navy,
        "axes.labelcolor": navy,
        "xtick.color": navy,
        "ytick.color": navy,
        "font.size": 12,
    }
)
fig = plt.figure(figsize=(16, 9), dpi=100)


def text(x, y, s, size=14, color=navy, bold=False, **kw):
    return fig.text(
        x, y, s, fontsize=size, color=color, weight="bold" if bold else "normal", **kw
    )


text(
    0.035,
    0.941,
    "Can DD-LS-ROM predict a wall impact it never saw in training?",
    24,
    navy,
    True,
)
clock = text(0.964, 0.941, "", 21, teal, True, ha="right")
cmap = LinearSegmentedColormap.from_list(
    "cold",
    [
        (0, "#211050"),
        (0.50, "#164b98"),
        (0.73, "#118dba"),
        (0.88, "#5cc9d1"),
        (0.96, "#c5eef2"),
        (1, "#f3f8fa"),
    ],
)


def panel(x, y, w, h, start, stop):
    ax = fig.add_axes([x, y, w, h])
    im = ax.imshow(
        np.zeros((128, 256)),
        origin="lower",
        extent=(start, stop, 0, 6.4),
        aspect="auto",
        interpolation="bilinear",
        vmin=-15,
        vmax=0,
        cmap=cmap,
    )
    ax.set_xticks(np.linspace(start, stop, 3 if stop - start <= 12.8 else 5))
    ax.set_yticks([0, 3.2, 6.4])
    ax.tick_params(labelsize=10, length=0, pad=5)
    for sp in ax.spines.values():
        sp.set_color("#b3c9d4")
    ax.spines["right"].set(color=orange, linewidth=3)
    return ax, im


train = []
labels = []
for j, x in enumerate([0.048, 0.315]):
    gap = 12.8 - data["training"][j]["farthest_front_m"] / 1000
    labels.append(
        (
            text(
                x,
                0.878,
                f"Training {'AB'[j]}   ·   {gap:.2f} km short of wall",
                13,
                teal,
                True,
            ),
            gap,
        )
    )
    train.append(panel(x, 0.685, 0.223, 0.177, 0, 12.8)[1])
text(0.048, 0.608, "Full-grid reference   ·   25.6 km", 15, navy, True)
full = panel(0.048, 0.377, 0.49, 0.212, 0, 25.6)[1]
text(
    0.048, 0.304, "DD-LS-ROM   ·   same 48 modes per field, no retraining", 15, teal, True
)
reduced = panel(0.048, 0.073, 0.49, 0.212, 0, 25.6)[1]
text(0.61, 0.878, "Right wall   /   last 6.4 km", 16, navy, True)
text(0.61, 0.839, "DD-LS-ROM field with the reference −1 K contour", 13)
ax, zoom = panel(0.61, 0.433, 0.225, 0.386, 19.2, 25.6)
text(0.862, 0.75, "Wall rise", 14, navy, True)
text(0.862, 0.697, "Reference", 12)
fr = text(0.862, 0.654, "", 15, navy, True)
text(0.862, 0.588, "DD-LS-ROM", 12)
pr = text(0.862, 0.545, "", 15, teal, True)
text(0.862, 0.483, "−1 K threshold", 11)
text(0.61, 0.352, "Relative L² error in temperature anomaly", 14, navy, True)
plot = fig.add_axes([0.61, 0.123, 0.348, 0.166])
plot.set(
    xlim=(0, 2100),
    ylim=(0, 0.46),
    xticks=[0, 600, 1200, 1590, 2100],
    yticks=[0, 0.2, 0.4],
    yticklabels=["0%", "0.2%", "0.4%"],
)
if optimized:
    ymax = max(0.09, 1.18 * np.nanmax([err, local]))
    plot.set_ylim(0, ymax)
    ticks = np.linspace(0, 0.9 * ymax, 3)
    plot.set_yticks(ticks, [f"{v:.2f}%" for v in ticks])
    text(
        0.048,
        0.014,
        f"{test['speedup']:.2f}× faster than the optimized full grid    ·    {test['speedup_vs_original_grid']:.2f}× faster than the original full grid",
        12,
        teal,
        True,
    )
plot.grid(axis="y", color="#d7e4ec")
plot.spines[["right", "top"]].set_visible(False)
plot.tick_params(labelsize=10)
plot.axvline(hit, ls="--", color=orange)
plot.text(
    hit - 35, 0.87 * plot.get_ylim()[1], "Impact", color=orange, ha="right", fontsize=11
)
plot.set_xlabel("Time (s)", fontsize=11, labelpad=1)
(gl,) = plot.plot([], [], color=blue, lw=2.5)
(wl,) = plot.plot([], [], color=teal, lw=2.5)
gt = text(0.61, 0.31, "", 12, blue, True)
wt = text(0.794, 0.31, "", 12, teal, True)
cb = fig.colorbar(
    full,
    cax=fig.add_axes([0.861, 0.813, 0.097, 0.012]),
    orientation="horizontal",
    ticks=[-15, 0],
)
cb.ax.tick_params(labelsize=9, pad=1)
cb.ax.set_title("Anomaly (K)", fontsize=11, pad=4)
text(
    0.048,
    0.014,
    (
        ""
        if optimized
        else "Distances in km. Training ends at 600 s. Orange lines mark the impermeable right wall."
    ),
    11,
)
text(0.61, 0.014, "ERF-inspired Boussinesq test   ·   Distances in km", 11)
contour = None


def draw(i):
    global contour
    clock.set_text(f"{int(t[i]):,} s")
    for a, b in zip(train, tr):
        a.set_data(b[min(i, 120)])
    for j, (label, gap) in enumerate(labels):
        label.set_text(
            "Training "
            + "AB"[j]
            + ("   ·   12.8 km" if i < 120 else f"   ·   {gap:.2f} km short of wall")
        )
    full.set_data(ref[i])
    reduced.set_data(rom[i])
    zoom.set_data(rom[i, :, -128:])
    if contour is not None:
        contour.remove()
    contour = ax.contour(
        np.arange(128) * 0.05 + 19.225,
        np.arange(128) * 0.05 + 0.025,
        ref[i, :, -128:],
        levels=[-1],
        colors=[navy],
        linewidths=1.7,
    )
    for txt, val in [(fr, hr[i]), (pr, ha[i])]:
        txt.set_text(f"{val/1000:.3f} km" if val else "—")
    for line, v in [(gl, err), (wl, local)]:
        line.set_data(t[: i + 1], v[: i + 1])
    gt.set_text(f"All cells   {err[i]:.3f}%")
    wt.set_text(
        "Last 800 m   " + (f"{local[i]:.3f}%" if np.isfinite(local[i]) else "—")
    )


draw(420)
fig.savefig(out / "Wall-impact.png")
if "--still" not in sys.argv:
    writer = FFMpegWriter(
        fps=15,
        codec="libx264",
        extra_args=["-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    with writer.saving(fig, str(out / "Wall-impact.mp4"), dpi=100):
        for i in [0] * 10 + list(range(0, 300, 2)) + list(range(300, 421)) + [420] * 30:
            draw(i)
            writer.grab_frame()
