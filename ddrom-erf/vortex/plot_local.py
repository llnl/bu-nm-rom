"""Draw the paired comparison with a common full-order reference."""

import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from vortex import ROOT

rows = json.loads((ROOT / "local_results.json").read_text())
assert len(rows) == 7
ink, teal, muted, grey = "#132f46", "#006d68", "#466377", "#b7cbd8"
fig = plt.figure(figsize=(14, 7.875), dpi=140, facecolor="white")


def label(x, y, s, size=14, color=ink, weight="normal"):
    fig.text(x, y, s, size=size, color=color, weight=weight)


label(0.06, 0.933, "DD-ROM    /    ERF     •     ISENTROPIC VORTEX", 12, teal, "bold")
label(0.06, 0.849, "Adaptive DD-LS-ROM with fewer flux evaluations", 25, ink, "bold")
label(
    0.06,
    0.788,
    "Speedup over the compiled full-grid solver   •   96 steps   •   One shared smooth-vortex basis   •   Final output only",
    14,
    muted,
)
for j, dense in enumerate([False, True]):
    data = [r for r in rows if r["dense"] == dense or r["grid"] == 256]
    ax = fig.add_axes([0.073 + 0.475 * j, 0.274, 0.39, 0.39])
    xs = np.arange(4)
    ax.set_title(
        ("Decreasing" if not dense else "Constant") + " vortex density",
        loc="left",
        color=ink,
        size=16,
        weight="bold",
        pad=17,
    )
    for x, key, c, title in [
        (-0.18, "local_rk3", grey, "Three stages"),
        (0.18, "local_history", teal, "Two stages after startup"),
    ]:
        vals = [r["speedup"][key] for r in data]
        rect = ax.bar(xs + x, vals, width=0.335, color=c, label=title)
        ax.bar_label(
            rect,
            labels=[f"{v:.2f}×" for v in vals],
            color=ink,
            fontsize=10.5,
            padding=4,
        )
    ax.set_xticks(xs, [f"{r['grid']:,}²\n{r['vortices']} vortices" for r in data])
    ax.set_ylim(0, 1.38 * max(r["speedup"]["local_history"] for r in data))
    ax.tick_params(colors=muted, length=0, pad=7, labelsize=11)
    ax.grid(axis="y", color="#e2ebef")
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=10, handlelength=1)
label(
    0.06,
    0.122,
    "Both methods used 28 flux samples per active patch. Final density-deficit error stayed below 0.82%.",
    14,
    ink,
    "bold",
)
label(
    0.06,
    0.061,
    "Smooth vortices in the standalone ERF extension. Medians of three paired runs include basis screening and exclude training and assembly.",
    11.4,
    muted,
)
fig.savefig(ROOT / "ERF-DD-FEM-Local.png")
