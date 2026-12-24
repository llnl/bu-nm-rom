"""Separate projection and time-integration errors on a fixed discrete Sod problem."""

import json

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np

from autoencoder import Gate
from benchmark import relative_l1
from continuous_elements import CellAverageGate
from pareto_elements import ModalPOD
from pareto_sod import OUT
from shock_tube import conserved, exact, primitive
from sod_elements import CompiledDG, rollout


def study():
    cells, width, steps, end = 256, 4, 320, 0.2
    x = (np.arange(cells) + 0.5) / cells
    initial = conserved(exact(x, 0))
    _, trajectory, _ = rollout(CompiledDG(cells, contact=True), initial, steps, 9, end)
    target = trajectory[-1]
    truth = primitive(target)
    fig, (field, errors) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    field.plot(x, truth[:, 0], color="#364f72", lw=2, label="Native DG(0)")
    colors = {"POD": "#b65816", "AE": "#00756b"}
    with np.load(OUT / "pareto-weights.npz") as w:
        # The same donor-fitted weights are frozen across each rank sweep.
        prefix = "targeted64_s4_rational_h4_"
        gate = Gate(*(w[prefix + k] for k in ("hidden", "bias", "output")),
                    float(w[prefix + "offset"]), "rational")
        models = [("POD", rank, ModalPOD(cells, w["targeted64_s4_basis"][:, :rank]))
                  for rank in (1, 2, 3, 4)]
        models.extend(("AE", rank, CellAverageGate(cells, width, w["scales"], gate, rank))
                      for rank in (1, 2, 4))
    rows = []
    for family, rank, model in models:
        projected = primitive(model.decode(model.encode(target)))
        _, saved, _ = rollout(model, initial, steps, 9, end)
        advanced = primitive(saved[-1])
        rows.append(dict(family=family, rank=rank,
                         projected_mean=float(relative_l1(projected, truth).mean()),
                         advanced_mean=float(relative_l1(advanced, truth).mean())))
        if rank == 2:
            field.plot(x, advanced[:, 0], color=colors[family], ls="--", lw=1.3,
                       label=f"{family}, rank 2")
    # Mark a specific four-cell tile and show every boundary on the global tube.
    tile = 43
    field.axvspan(tile / 64, (tile + 1) / 64, color="#875399", alpha=0.20)
    field.vlines(np.arange(65) / 64, 1.05, 1.085, lw=0.7, color="#6b7e8a")
    field.annotate("One 4-cell element", xy=((tile + 0.5) / 64, 1.06),
                   xytext=(0.53, 0.83), arrowprops={"arrowstyle": "->"}, fontsize=9)
    field.set(xlim=(0, 1), ylim=(0.05, 1.12), xlabel="Position along the assembled Sod tube",
              ylabel="Density at t = 0.2", title="64 coupled elements on 256 cells")
    field.legend(frameon=False, fontsize=9)
    for family, color in colors.items():
        family_rows = [r for r in rows if r["family"] == family]
        for metric, label, style in (("projected_mean", "projected snapshot", ":"),
                                     ("advanced_mean", "independent solve", "-")):
            errors.plot([r["rank"] for r in family_rows], [100 * r[metric] for r in family_rows],
                        marker="o", color=color, ls=style, label=f"{family} · {label}")
    errors.set(xticks=[1, 2, 3, 4], xlabel="Coordinates per field per 4-cell element",
               ylabel="Mean relative L¹ error (%)", title="Where rank reduction changes the result")
    errors.set_yscale("symlog", linthresh=0.05)
    errors.set_yticks([0, 0.05, 0.1, 0.3, 1, 3, 6])
    errors.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    errors.legend(frameon=False, fontsize=9)
    for ax in (field, errors):
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(OUT / "sod-rank-recovery.png", dpi=155)
    plt.close(fig)
    (OUT / "sod-rank-recovery.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    study()
