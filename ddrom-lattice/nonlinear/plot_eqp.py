"""Show timing scatter and error over the same loading history."""

import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from eqp_fit import DEST

report = json.loads((DEST / "benchmark.json").read_text())
n = max(map(int, report))
r = report[str(n)]
rules = json.loads((DEST / "training.json").read_text())["rules"]
styles = [
    ("greedy", "Greedy NNLS", "#37475b", "o"),
    ("librom", "libROM EQP", "#016797", "s"),
    ("lp", "LP-EQP", "#ba501e", "^"),
    ("hybrid", "libROM + LP", "#008469", "D"),
]
fig = plt.figure(figsize=(14, 7.4), facecolor="white")
navy = "#132f49"
fig.text(
    0.055,
    0.905,
    "Quadrature choices for nonlinear lattice compression",
    color=navy,
    weight="bold",
    fontsize=23,
)
fig.text(
    0.055,
    0.847,
    f"{n**3:,} cells   /   Same POD basis and nonlinear solver   /   Full FEM median {r['median_total_s']['full']:.2f} s",
    fontsize=14,
    color="#455972",
)
ax = fig.add_axes([0.085, 0.24, 0.41, 0.47])
t = fig.add_axes([0.661, 0.24, 0.25, 0.47])
for panel in [ax, t]:
    panel.spines[["right", "top"]].set_visible(False)
    panel.tick_params(labelsize=11, colors=navy)
    panel.grid(axis="y" if panel is ax else "x", color="#dce4eb")
    panel.set_axisbelow(True)
ax.set_title(
    "Displacement error relative to full FEM",
    fontsize=15,
    loc="left",
    pad=15,
    color=navy,
)
t.set_title("Time for all eight steps", fontsize=15, loc="left", pad=15, color=navy)
ticks = []
for i, (k, label, color, marker) in enumerate(styles):
    vals = r["comparison"][k]["relative_errors"]["displacement"]
    ax.plot(
        [x["strain"] * 100 for x in r["steps"][k]],
        vals,
        marker=marker,
        color=color,
        ms=6,
        lw=2,
        label=label,
    )
    seconds = np.array([x["total_s"] for x in r["timings"][k]])
    ticks.append(f"{label}\n{rules[k]['samples']} points")
    t.scatter(
        seconds,
        i + np.linspace(-0.14, 0.14, len(seconds)),
        color=color,
        alpha=0.6,
        s=38,
    )
    t.plot([np.median(seconds)] * 2, [i - 0.22, i + 0.22], color=color, lw=2.8)
    t.text(
        1.03,
        i,
        f"{np.median(seconds):.3f} s",
        transform=t.get_yaxis_transform(),
        va="center",
        fontsize=11,
        color=color,
    )
t.set_yticks(range(len(ticks)), ticks)
t.set_ylim(len(ticks) - 0.5, -0.5)
t.set_xlabel("Wall time (s)", fontsize=12)
t.margins(x=0.11)
t.locator_params(axis="x", nbins=5)
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=2))
ax.set_ylim(bottom=0)
ax.set_xlabel("Nominal shortening (%)", fontsize=12)
ax.legend(loc="upper left", fontsize=10, frameon=False, ncol=2)
fig.text(
    0.055,
    0.07,
    "Each dot represents one run. Vertical marks show medians. Timings include setup and field reconstruction.",
    fontsize=12,
    color="#455972",
)
fig.savefig(DEST / "comparison.png", dpi=140)
