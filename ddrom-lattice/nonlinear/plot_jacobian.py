"""Plot errors over the two 1,000-cell compression paths."""

import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from jacobian_eqp import OUT


def plot():
    report = json.loads((OUT / "benchmark.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True, sharey="row")
    styles = [
        ("force_only", "Force only", "#828B97", "--", "v"),
        ("work_only", "Work only", "#9B6496", ":", "^"),
        ("librom", "Original libROM", "#BE520D", "-", "s"),
        ("jacobian", "Jacobian matching", "#006789", "-", "o"),
    ]
    for col, (case, title) in enumerate(
        [("10", "Original load"), ("shifted_10", "Shifted load")]
    ):
        data = report[case]
        x = np.array([r["strain"] for r in data["steps"]["full"]]) * 100
        axes[0, col].set_title(title, weight="bold")
        for row, (quantity, label) in enumerate(
            [
                ("displacement", "Displacement error (%)"),
                ("force_N", "Reaction error (%)"),
            ]
        ):
            ax = axes[row, col]
            for key, name, color, line, marker in styles:
                result = data["comparison"][key]
                y = 100 * np.array(result["relative_errors"][quantity])
                ax.plot(
                    x,
                    y,
                    ls=line,
                    marker=marker,
                    markersize=4,
                    color=color,
                    lw=2,
                    label=f"{name} ({result['points']})",
                )
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.24)
            ax.set_xticks(x)
            if col == 0:
                ax.set_ylabel(label)
            if row == 1:
                ax.set_xlabel("Nominal compression (%)")
    for pair in axes:
        pair[0].set_ylim(
            0, 1.08 * max(max(line.get_ydata()) for ax in pair for line in ax.lines)
        )
    fig.suptitle(
        "Quadrature accuracy on the 1,000-cell lattice",
        fontsize=17,
        weight="bold",
        y=0.98,
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.934),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(OUT / "errors.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    plot()
