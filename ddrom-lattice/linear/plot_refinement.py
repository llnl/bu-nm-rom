"""Compare interface reduction and mesh error on a fixed specimen."""

import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from refinement import OUT

data = json.loads((OUT / "study.json").read_text())["tests"]
x = np.arange(2, 7)
rows = [data[f"4_{3*i}"]["methods"] for i in x]
navy = "#102D46"
teal = "#007972"
rust = "#C15828"
grey = "#52677B"
fig, axes = plt.subplots(1, 3, figsize=(16, 6.7))
fig.subplots_adjust(left=0.06, right=0.975, top=0.69, bottom=0.22, wspace=0.32)
fig.text(
    0.045,
    0.89,
    "Mesh refinement in a 4 × 4 × 4 lattice",
    weight="bold",
    fontsize=28,
    color=navy,
)
fig.text(
    0.046,
    0.806,
    "Off-center compression   /   Same strut dimensions and material   /   18 training loads on 2 × 2 × 2 cells at each resolution",
    fontsize=15,
    color=grey,
)
for ax in axes:
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color("#B7C7D3")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DEE6ED")
    ax.tick_params(length=0, labelsize=11, pad=7, colors=grey)
    ax.set_xticks(x)
    ax.set_xlim(1.85, 6.15)
    ax.set_xlabel("Elements across a strut", color=grey, labelpad=10, fontsize=12)


def values(method, field):
    return np.array([row[method]["cases"]["eccentric"][field] for row in rows])


def line(ax, y, label, color, marker):
    ax.plot(x, y, label=label, color=color, marker=marker, markersize=7, lw=2.5)


a, b, c = axes
a.set_title(
    "Reaction force (N)", loc="left", weight="bold", fontsize=16, color=navy, pad=15
)
line(a, values("full", "force_N"), "Full FEM", navy, "o")
a.set_ylim(153, 164)
a.set_yticks([154, 156, 158, 160, 162])
for j in (0, 4):
    y = values("full", "force_N")[j]
    a.annotate(
        f"{y:.2f} N",
        (x[j], y),
        xytext=(0, 13 if j == 0 else 22),
        textcoords="offset points",
        ha="left" if j == 0 else "right",
        fontsize=12,
        color=navy,
    )
a.text(
    0.03,
    0.09,
    "Full FEM",
    transform=a.transAxes,
    color=navy,
    weight="bold",
    fontsize=12,
)
b.set_title(
    "Relative energy-norm error (%)",
    loc="left",
    weight="bold",
    fontsize=16,
    color=navy,
    pad=15,
)
line(
    b,
    values("coarse10", "energy_norm") * 100,
    "10, transferred from coarse mesh",
    rust,
    "s",
)
line(b, values("trained13", "energy_norm") * 100, "13, trained on each mesh", teal, "o")
b.set_ylim(0, 2.3)
b.legend(frameon=False, fontsize=10, loc="upper left")
c.set_title(
    "First solve with setup (ms)",
    loc="left",
    weight="bold",
    fontsize=16,
    color=navy,
    pad=15,
)
for method, label, color, m in [
    ("full", "Direct FEM", navy, "o"),
    ("exact_cg", "Condensed FEM", rust, "s"),
    ("trained13", "13-coordinate DD-FEM", teal, "D"),
]:
    line(c, np.array([row[method]["fresh_s"] * 1000 for row in rows]), label, color, m)
c.set_yscale("log")
c.set_ylim(10, 6000)
c.legend(frameon=False, fontsize=10, loc="upper left")
fig.text(
    0.046,
    0.055,
    "Times are medians of three runs. The condensed solver retains all interface coordinates. Training and cell preparation are excluded.",
    fontsize=12,
    color=grey,
)
fig.savefig(OUT / "refinement.png", dpi=160)
