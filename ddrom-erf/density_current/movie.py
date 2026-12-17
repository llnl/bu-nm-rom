import sys
import json
from pathlib import Path
import numpy as np

import density as d

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import LineCollection

w = Path(__file__).resolve().parent
data = [np.load(w / f"training{i}.npy", mmap_mode="r") for i in range(2)] + [
    np.load(w / "prediction.npy", mmap_mode="r")
]
mask = np.load(w / "mask.npy")
res = json.loads((w / "results.json").read_text())
idx = np.array(res["sites"])
stats = res["results"]
fast = stats["sampled_dd"]
speed = stats["matched_active_full"]["median_s"] / fast["median_s"]
err = 100 * fast["relative_error"]
stem = str(w / "Density-Current-Hyper-Grids")
ink = "#102e45"
teal = "#006b69"
rust = "#ae4019"
gray = "#425f73"
cmap = LinearSegmentedColormap.from_list(
    "cold",
    [
        (0, "#220c44"),
        (0.35, "#403097"),
        (0.60, "#1965ab"),
        (0.80, "#0496ad"),
        (0.91, "#4fbfc0"),
        (0.975, "#bde8e9"),
        (1, "#f7fafb"),
    ],
)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": gray,
        "ytick.color": gray,
        "axes.edgecolor": "#7993a1",
        "font.size": 11,
    }
)
fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="white")


def txt(x, y, s, size=13, c=ink, b=False, **kw):
    return fig.text(
        x, y, s, fontsize=size, color=c, weight="bold" if b else "normal", **kw
    )


txt(0.045, 0.927, "Density current on a domain twice the training width", 25, ink, True)
txt(0.045, 0.871, "Two 12.8 km training runs with 512 patches each", 15, teal, True)
tc = txt(0.701, 0.871, "", 14, teal, True, ha="right")
txt(0.045, 0.825, "Training A", 14, ink, True)
txt(0.142, 0.825, "−13 K, 3.7 km radius", 12, gray)
txt(0.390, 0.825, "Training B", 14, ink, True)
txt(0.487, 0.825, "−17 K, 4.3 km radius", 12, gray)
txt(0.045, 0.432, "Hyper-reduced DD-LS-ROM", 15, ink, True)
txt(0.269, 0.432, "25.6 km, 1,024 patches, −15 K, 4.0 km radius", 11.5, gray)
pc = txt(0.701, 0.432, "", 14, teal, True, ha="right")
ims = []


def grid(ax, nx, ny, step, alpha):
    w = nx * step
    h = ny * step
    lines = [[(i * step, 0), (i * step, h)] for i in range(1, nx)] + [
        [(0, i * step), (w, i * step)] for i in range(1, ny)
    ]
    ax.add_collection(LineCollection(lines, colors=ink, linewidths=0.52, alpha=alpha))


for i, (left, base, width) in enumerate(
    [(0.045, 0.531, 0.311), (0.390, 0.531, 0.311), (0.062, 0.137, 0.622)]
):
    ax = fig.add_axes([left, base, width, 0.622 * 4 / 9])
    W = 12.8 if i < 2 else 25.6
    ims.append(
        ax.imshow(
            data[i][0],
            origin="lower",
            extent=(0, W, 0, 6.4),
            cmap=cmap,
            vmin=-17,
            vmax=0,
            interpolation="nearest",
        )
    )
    grid(ax, round(W / 0.4), 16, 0.4, 0.21)
    ax.set_xticks(
        np.arange(0, W + 0.01, 3.2), [f"{v:g}" for v in np.arange(0, W + 0.01, 3.2)]
    )
    ax.set_yticks([0, 3.2, 6.4], ["0", "3.2", "6.4"])
    ax.tick_params(length=3, pad=4, labelsize=10)
    if i != 1:
        ax.set_ylabel("Height (km)", fontsize=11)
    if i == 2:
        ax.axvline(12.8, color=rust, ls=(0, (4, 3)), lw=1.6)
        ax.get_xticklabels()[4].set_color(rust)
        ax.text(13.12, 5.77, "Training width", color=rust, fontsize=10, va="center")
        ax.set_xlabel("Horizontal distance (km)", fontsize=11)
        main = ax
x = 0.731
txt(x, 0.862, f"{speed:.2f}× matched speed", 22, teal, True)
txt(x, 0.818, "Active full order / sampled ROM", 12, ink)
txt(
    x,
    0.776,
    f"{stats['matched_active_full']['median_s']:.3f} s / {fast['median_s']:.3f} s",
    13,
    gray,
)
txt(x, 0.691, f"{err:.4f}%", 22, teal, True)
txt(x, 0.65, "Relative L² error at 900 s", 13, ink)
txt(x, 0.609, "in the anomaly vs. FP64", 12, gray)
txt(x, 0.533, "400 m × 400 m patches", 15, ink, True)
txt(x, 0.494, "Dots mark residual evaluations", 11.5, gray)
zoom = []
boxes = []
for j, (color, sites, lab) in enumerate(
    [("#ac370b", np.arange(64), "All 64 cells"), ("#006b69", idx, "16 samples")]
):
    left = x + 0.134 * j
    pax = fig.add_axes([left, 0.271, 0.106, 0.106 * 16 / 9])
    zoom.append(
        pax.imshow(
            data[2][0, :8, :8],
            origin="lower",
            extent=(0, 8, 0, 8),
            cmap=cmap,
            vmin=-17,
            vmax=0,
            interpolation="nearest",
        )
    )
    grid(pax, 8, 8, 1, 0.38)
    pax.scatter(
        sites // 8 + 0.5,
        sites % 8 + 0.5,
        s=22 if not j else 41,
        c=color,
        linewidths=0.75,
        edgecolors="white",
        zorder=5,
    )
    pax.set_xticks([])
    pax.set_yticks([])
    for sp in pax.spines.values():
        sp.set_color(color)
        sp.set_linewidth(1.6)
    txt(left + 0.053, 0.23, lab, 11.5, color, True, ha="center")
    for ec, lw in [("white", 3.7), (color, 2.15)]:
        box = Rectangle(
            (0, 0), 0.4, 0.4, edgecolor=ec, facecolor="none", lw=lw, zorder=8
        )
        main.add_patch(box)
        boxes.append(box)
txt(x, 0.157, "Potential temperature anomaly (K)", 11.5, ink, True)
cb = fig.colorbar(
    ims[0],
    cax=fig.add_axes([x, 0.111, 0.238, 0.021]),
    orientation="horizontal",
    ticks=[-17, -12, -8, -4, 0],
)
cb.ax.tick_params(labelsize=10, length=3)
txt(
    0.045,
    0.018,
    f"Against the unscreened FP32 full grid: {stats['single_dense_full']['median_s'] / fast['median_s']:.2f}×. "
    "48 modes per field. Seven-run medians exclude training.",
    10.5,
    gray,
)


# Use the actual solver mask for each 5 s interval, including the last step to 900 s.
def update(i):
    for j, im in enumerate(ims):
        im.set_data(data[j][min(i, 120) if j < 2 else i])
    tc.set_text("%d s" % min(i * 5, 600) + ("  (held)" if i > 120 else ""))
    pc.set_text("%d s" % (i * 5))
    u = data[2][i]
    m = mask[min(179, i)]
    f = d.front(u)
    if np.isfinite(f):
        col = max(0, int(f // 400) - 1)
        row = int(np.argmin(u[:10, col * 8 : col * 8 + 8].min(axis=1)) // 8)
    else:
        iz, ix = np.unravel_index(u.argmin(), u.shape)
        row, col = iz // 8, ix // 8
    for j, n in enumerate((64, 16)):
        rr, cc = np.where(m == n)
        cost = (rr - row) ** 2 + (cc - col) ** 2
        k = cost.argmin()
        r, c = rr[k], cc[k]
        for box in boxes[2 * j : 2 * j + 2]:
            box.set_xy((c * 0.4, r * 0.4))
        zoom[j].set_data(u[r * 8 : r * 8 + 8, c * 8 : c * 8 + 8])


for i in [0, 120, 180]:
    update(i)
    fig.savefig(f"{stem}-{i * 5}s.png", dpi=120)
if "--still" not in sys.argv:
    writer = FFMpegWriter(
        fps=12,
        codec="libx264",
        extra_args=[
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "16",
            "-threads",
            "4",
            "-movflags",
            "+faststart",
        ],
    )
    with writer.saving(fig, stem + ".mp4", 120):
        for i in range(181):
            update(i)
            for _ in range({0: 12, 120: 18, 180: 30}.get(i, 1)):
                writer.grab_frame()
