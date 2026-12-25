"""Show the two AE geometries used for the fastest and most accurate target controls."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


def plot_assemblies(selections, x, fine_density, path):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 5.3), layout="constrained",
                             gridspec_kw={"width_ratios": (1, 1.55)})
    learned = "#00756b"
    face = "#754e83"
    for (geometry, field), (label, row, model, density) in zip(axes, selections, strict=True):
        native = getattr(model, "model", model)
        elements = native.cells // native.size
        fit = row.get("fit_cells") or row.get("block_size") or native.size
        means = row["unknowns"] // (3 * elements)
        geometry.set(xlim=(-0.06, 1.06), ylim=(0.0, 1.0))
        geometry.axis("off")
        geometry.set_title(label, loc="left", fontsize=12, weight="bold")
        geometry.text(0, 0.87, f"Local donor patch · {fit} cells", fontsize=10)
        geometry.add_patch(Rectangle((0, 0.60), 0.72, 0.18, fc="#d4ede6", ec=learned))
        geometry.vlines(np.linspace(0, 0.72, fit + 1), 0.60, 0.78, color=learned, lw=1.2)
        coordinates = "mean" if means == 1 else "means"
        geometry.text(0, 0.43, f"Density, momentum, energy → {means} {coordinates} per field", fontsize=9)
        geometry.text(0, 0.24, r"Shared face flux    $-\hat{F}$ on left    $+\hat{F}$ on right", fontsize=10, color=face)
        bin_label = "bin" if native.size == 1 else "bins"
        geometry.text(0, 0.05, f"{elements} elements · {native.size} {bin_label}/element · {row['steps']} steps", fontsize=9)
        field.plot(x, fine_density, color="#45678b", lw=1.5, label="Fine DG(0)")
        field.plot(x, density, color=learned, lw=1.5, ls="--", label="Autoencoder")
        location = int(0.68 * elements)
        edges = np.arange(elements + 1) / elements
        field.vlines(edges, 1.05, 1.09, color="#78919a", lw=0.55)
        field.axvspan(edges[location], edges[location + 1], color=learned, alpha=0.18)
        field.axvline(edges[location + 1], color=face, ls=":", lw=1)
        field.set(xlim=(0, 1), ylim=(0, 1.13), ylabel="Density at t = 0.2")
        field.spines[["top", "right"]].set_visible(False)
    axes[0, 1].set_title("Assembled tube · highlighted element and its right flux", fontsize=11)
    axes[-1, 1].set_xlabel("Position along the unit tube")
    axes[0, 1].legend(fontsize=9, loc="center left", frameon=False)
    fig.savefig(path, dpi=155)
    plt.close(fig)
