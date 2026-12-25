"""Plot measured Sod Pareto fronts and a fixed-support latent-dimension experiment."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from pareto_sod import OUT


def plot():
    report = json.loads((OUT / "ae-tuning-pareto.json").read_text())
    rows = {r["id"]: r for r in report["configurations"] if "seconds" in r}
    fig, (front, accuracy, cost) = plt.subplots(
        1,
        3,
        figsize=(14, 4.8),
        gridspec_kw={"width_ratios": [1.65, 1, 1]},
        layout="constrained",
    )
    fig.suptitle(
        "Sod shock tube  |  Tuning the local autoencoder",
        fontsize=17,
        fontweight="bold",
    )
    styles = [
        ("full_dg", "Full DG", "#34465c", "--"),
        ("previous_pod", "Previous POD", "#516b39", ":"),
        ("previous_ae", "Previous AE", "#b05212", "-."),
        ("anchor", "Default on expanded grid", "#ac6686", "--"),
        ("gate_off", "Learned gate off", "#848b92", ":"),
        ("selected", "Locally tuned AE", "#006f87", "-"),
    ]
    for group, label, color, line in styles:
        points = [rows[key] for key in report["study_fronts"]["mean"][group]]
        front.plot(
            [r["speedup"] for r in points],
            [100 * r["error"]["mean"] for r in points],
            linestyle=line,
            color=color,
            marker="o" if group == "selected" else ".",
            ms=3.5,
            lw=2 if group == "selected" else 1.4,
            label=label,
        )
    front.set(
        xscale="log",
        yscale="log",
        xlim=(0.9, 75),
        ylim=(0.045, 2.1),
        title="Measured Pareto fronts",
        xlabel="Speedup vs. fine DG (×)",
        ylabel="Final mean relative L1 error (%)",
    )
    front.set_xticks([1, 2, 5, 10, 20, 50], labels=["1", "2", "5", "10", "20", "50"])
    front.set_yticks(
        [0.05, 0.1, 0.2, 0.3, 0.5, 1, 2],
        labels=["0.05", "0.1", "0.2", "0.3", "0.5", "1", "2"],
    )
    front.legend(fontsize=8, frameon=False, loc="upper left")
    ranks = [1, 2, 4, 8]
    for group, label, color, line in [styles[3], styles[-1]]:
        fixed = [rows.get(f"{group}-n4096-s16-k{k}-t1440") for k in ranks]
        for ax, variable in ((accuracy, "error"), (cost, "cost")):
            values = [
                (
                    100 * r["error"]["mean"]
                    if variable == "error"
                    else 1000 * r["seconds"]
                )
                if r
                else float("nan")
                for r in fixed
            ]
            ax.plot(
                ranks,
                values,
                color=color,
                ls=line,
                marker="o",
                lw=2,
                label="Default" if group == "anchor" else "Tuned",
            )
    for ax, title, ylabel in [
        (accuracy, "Accuracy at fixed support", "Final mean relative L1 error (%)"),
        (cost, "Cost at fixed support", "Median online runtime (ms)"),
    ]:
        ax.set(
            xscale="log",
            yscale="log",
            xlabel="Latent coordinates per field per element",
            ylabel=ylabel,
            title=title,
        )
        ax.set_xticks(ranks, labels=[str(k) for k in ranks])
        ax.minorticks_off()
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        ax.legend(loc="best", frameon=False, fontsize=8)
        ax.text(
            0.02,
            -0.20,
            "16 cells/element  ·  4,096 cells  ·  1,440 steps",
            transform=ax.transAxes,
            fontsize=8.5,
        )
    accuracy.set(yscale="linear", ylim=(0.12, 0.52))
    accuracy.set_yticks([0.15, 0.2, 0.3, 0.4, 0.5])
    cost.set_yticks([20, 50, 100, 200, 500], labels=["20", "50", "100", "200", "500"])
    for ax in (front, accuracy, cost):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.23)
        ax.set_axisbelow(True)
        ax.set_title(ax.get_title(), fontsize=12, pad=9)
    fig.savefig(OUT / "ae-tuning-pareto.png", dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
