"""Show the measured POD and autoencoder elements at the 0.30% analytic error budget."""

import json

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from benchmark import relative_l1
from compare_sod_references import FIELDS, archived_models
from pareto_sod import OUT
from shock_tube import conserved, exact, local_runs, primitive
from sod_elements import rollout

POD, AE, FACE = "#ac541b", "#00776a", "#654389"
INTERFACE = 350  # In the moving-contact region of the final Sod solution.


def element_pair(ax, size, color, name, state, stepper):
    ax.set_title(name, loc="left", color=color, fontsize=13, weight="bold")
    ax.set(xlim=(-1.12, 1.12), ylim=(-0.8, 1.3))
    ax.axis("off")
    ax.text(-1.0, 1.00, f"{size} native cells per element   ·   {state}", fontsize=10)
    for left in (-1, 0):
        ax.add_patch(Rectangle((left, 0.24), 1, 0.34, facecolor=color,
                               alpha=0.24 if left == -1 else 0.09))
        for edge in np.linspace(left, left + 1, size + 1):
            ax.plot([edge, edge], [0.24, 0.58], color=color, lw=0.9)
        ax.plot([left, left + 1, left + 1, left, left], [0.24, 0.24, 0.58, 0.58, 0.24],
                color=color, lw=1.25)
    ax.text(-0.5, 0.67, f"Element {INTERFACE}", ha="center", fontsize=10)
    ax.text(0.5, 0.67, f"Element {INTERFACE + 1}", ha="center", fontsize=10)
    ax.plot([0, 0], [0.15, 0.61], color=FACE, lw=3)
    ax.text(-0.5, -0.05, r"$-\widehat{F}$ in left balance", ha="center", fontsize=10)
    ax.text(0.5, -0.05, r"$+\widehat{F}$ in right balance", ha="center", fontsize=10)
    ax.text(-1, -0.46, stepper, fontsize=10)


def render(report):
    rows = {r["id"]: r for r in report["configurations"]}
    pod = rows["POD-size-1291"]
    ae = rows["selected-n2048-s4-k1-t400"]
    n = report["common_cells"]
    x = (np.arange(n) + 0.5) / n
    initial = conserved(exact(x, 0))
    models = archived_models()
    for row, size in ((pod, 8), (ae, 4)):
        if row["block_size"] != size or row["native_cells"] // size != 512:
            raise ValueError("The published operating points changed; update the element diagram")
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 5.9),
                             gridspec_kw={"height_ratios": [1.25, 1]}, layout="constrained")
    fig.suptitle("From local training tubes to 512 coupled elements", fontsize=17, weight="bold")
    train, solved = axes[0]
    # This Riemann tube occurs in the training sets of both selected models.
    run = local_runs(128, 1, 73, "riemann")
    start = next(run)[2].copy()
    sample = next(q.copy() for _, step, q, _ in run if step == 128)
    train.plot(np.arange(512) + 0.5, start[:, 0], color="#687982", ls="--", lw=1,
               label="Initial jump")
    train.plot(np.arange(512) + 0.5, sample[:, 0], color="#24465e", lw=2, label="Training snapshot")
    train.axvspan(128, 384, color="#7897b0", alpha=0.13)
    train.text(0.5, 0.03, "Central 256 cells retained", transform=train.transAxes,
               ha="center", bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"}, fontsize=10)
    for left, size, color, label, offset in (
        (152, 8, POD, "POD · 8 cells", (-68, 24)), (196, 4, AE, "AE · 4 cells", (14, 28))
    ):
        train.axvspan(left, left + size, color=color, alpha=0.42)
        train.annotate(label, (left + size / 2, sample[left, 0]), xytext=offset,
                       textcoords="offset points", color=color, fontsize=9,
                       arrowprops={"arrowstyle": "-", "color": color})
    train.set(title="Local training · one of the original tubes", xlabel="Native cell in training tube",
              ylabel="Density", xlim=(0, 512))
    train.margins(y=0.45)
    train.legend(loc="upper right", fontsize=8, frameon=False)

    for row, label, color, style in ((pod, "POD", POD, "-"), (ae, "AE", AE, "--")):
        _, states, _ = rollout(models[row["id"]], initial, row["steps"], report["times"], report["end_time"])
        fields = primitive(states[-1])
        np.testing.assert_allclose(relative_l1(fields, exact(x, report["end_time"])),
                                   [row["error"][f] for f in FIELDS], rtol=1e-6)
        solved.plot(x, fields[:, 0], label=label, color=color, ls=style, lw=1.8)
    face_x = INTERFACE / 512
    solved.axvline(face_x, color=FACE, ls=":", lw=1.5)
    solved.annotate("Interface enlarged below", (face_x, 0.51), xytext=(0.41, 0.75),
                    fontsize=9, color=FACE, arrowprops={"arrowstyle": "->", "color": FACE})
    solved.set(title="Assembled solve · final density at t = 0.2", xlabel="Position along Sod tube",
               ylabel="Density", xlim=(0, 1))
    solved.legend(loc="center left", fontsize=9, frameon=False)
    for boundary in np.arange(0, 513, 32) / 512:
        solved.plot([boundary, boundary], [1.10, 1.14], color="#547082", lw=0.8)
    solved.hlines(1.12, 0, 1, color="#547082", lw=0.6)
    solved.plot(face_x, 1.12, "|", color=FACE, ms=9, mew=2)
    solved.text(0.5, 1.18, "512 elements · tick every 32", ha="center", fontsize=9)
    solved.set_ylim(0.07, 1.29)
    for ax in axes[0]:
        ax.title.set_fontsize(12)
        ax.spines[["top", "right"]].set_visible(False)
    element_pair(axes[1, 0], 8, POD, "POD · tiled on 4,096 native cells",
                 "mean + one odd mode per field", "3,072 coordinates   ·   440 limited RK2 steps")
    element_pair(axes[1, 1], 4, AE, "Autoencoder · tiled on 2,048 native cells",
                 "one mean per field", "1,536 means   ·   400 steps with half-step face prediction")
    fig.savefig(OUT / "sod-tuned-assembly.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    render(json.loads((OUT / "ae-tuning-pareto.json").read_text()))
