"""Compare end-to-end timing, iteration counts and errors."""

import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from run_global import DEST


def plot():
    report = json.loads((DEST / "benchmark.json").read_text())
    data = max(
        (r for r in report.values() if not r["shifted"]), key=lambda r: r["cells"]
    )
    keys = ["baseline", "recycled", "optimized"]
    labels = ["Previous", "Recycled", "Optimized"]
    colors = ["#657080", "#368396", "#07587D"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained")
    fig.suptitle(
        f"Nonlinear compression of {data['cells']**3:,} cells with 178 samples per cell",
        weight="bold",
        fontsize=15,
    )
    ax = axes[0]
    for i, (key, color) in enumerate(zip(keys, colors)):
        val = data["median_s"][key]
        ax.barh(i, val, color=color, height=0.58)
        ax.text(val + 0.03, i, f"{val:.3f} s", va="center", fontsize=10)
    ax.set_yticks(range(3), labels)
    ax.set_xlim(0, 1.38 * data["median_s"]["baseline"])
    ax.invert_yaxis()
    ax.set_xlabel("Setup and eight load steps (s)")
    ax.set_title("Median DD-FEM runtime")
    x = 100 * np.array([r["strain"] for r in data["steps"]["full"]])
    for key, name, color, marker in zip(
        keys[::2], labels[::2], colors[::2], ["o", "x"]
    ):
        axes[1].plot(
            x,
            [r["iterations"] for r in data["steps"][key]],
            color=color,
            marker=marker,
            label=name,
        )
        axes[2].plot(
            x,
            100 * np.array(data["comparison"][key]["relative_errors"]["displacement"]),
            color=color,
            marker=marker,
            ms=8 if key == "baseline" else 6,
            markerfacecolor="white",
            label=name,
        )
    for ax, title in zip(
        axes[1:], ["Nonlinear iterations", "Displacement error vs FEM (%)"]
    ):
        ax.set_title(title)
        ax.set_xlabel("Nominal compression (%)")
        ax.set_xticks(x)
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, loc="upper left")
        ax.grid(axis="y", alpha=0.2)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(DEST / "performance.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot()
