"""Render only nondominated Sod configurations and export their solver settings."""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from pareto_sod import METHODS, METRICS, OUT

STYLES = {
    "DG": ("Full DG", "#354b73", "o"),
    "POD": ("POD DD-FEM", "#bd5b20", "s"),
    "AE": ("Autoencoder DD-FEM", "#007a72", "^"),
}


def draw(ax, data, by_id, metric, *, intervals=False):
    for method in METHODS:
        points = [by_id[key] for key in data["fronts"][metric][method]]
        points.sort(key=lambda row: row["speedup"])
        speed = np.array([r["speedup"] for r in points])
        err = [100 * r["error"][metric] for r in points]
        name, color, marker = STYLES[method]
        if intervals:
            q = np.array([row["iqr_seconds"] for row in points])
            ax.hlines(
                err,
                data["baseline_seconds"] / q[:, 1],
                data["baseline_seconds"] / q[:, 0],
                color=color,
                alpha=0.4,
                lw=1.1,
            )
        ax.plot(
            speed,
            err,
            label=name,
            color=color,
            marker=marker,
            lw=1.5,
            markersize=4.4,
            markeredgecolor="white",
            markeredgewidth=0.45,
        )
    ax.set(xscale="log", yscale="log", xlabel="Online speedup vs. reference DG (×)")
    for axis in [ax.xaxis, ax.yaxis]:
        axis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=20))
        axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        axis.set_minor_formatter(NullFormatter())
    ax.grid(which="major", color="#dce2e7", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def plot():
    data = json.loads((OUT / "pareto-sod.json").read_text())
    by_id = {r["id"]: r for r in data["configurations"]}
    rows = []
    for metric in METRICS:
        for method in METHODS:
            for key in data["fronts"][metric][method]:
                row = by_id[key]
                settings = {
                    k: v
                    for k, v in row.items()
                    if k not in ("error", "timings", "iqr_seconds")
                }
                rows.append(
                    dict(
                        metric=metric,
                        error_percent=100 * row["error"][metric],
                        **settings,
                    )
                )
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / "pareto-fronts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelcolor": "#283a49",
            "text.color": "#223541",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    ref = f"1× = {1000 * data['baseline_seconds']:.1f} ms  ·  4,096-cell DG(0), 2,160 steps"
    fig, ax = plt.subplots(figsize=(9, 5.9))
    fig.subplots_adjust(left=0.12, bottom=0.20, top=0.75, right=0.96)
    fig.text(
        0.12, 0.94, "Sod shock tube: speed versus accuracy", fontsize=20, weight="bold"
    )
    fig.text(
        0.12,
        0.883,
        "Method-specific Pareto fronts at t = 0.2  ·  lower error and higher speedup are better",
    )
    draw(ax, data, by_id, "mean", intervals=True)
    ax.set_ylabel("Mean relative L1 error (%)")
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.015),
        ncols=3,
        frameon=False,
        borderaxespad=0,
    )
    fig.text(0.12, 0.09, ref, fontsize=9)
    fig.text(
        0.12,
        0.045,
        "Markers are measured settings. Horizontal bars show the interquartile range across seven online runs.",
        fontsize=9,
    )

    fields, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    fields.subplots_adjust(left=0.065, right=0.985, top=0.73, bottom=0.22, wspace=0.26)
    fields.text(
        0.065,
        0.94,
        "Sod shock tube: Pareto fronts by field",
        fontsize=18,
        weight="bold",
    )
    for ax, metric in zip(axes, METRICS[1:], strict=True):
        draw(ax, data, by_id, metric)
        ax.set_title(metric.capitalize(), loc="left", weight="bold")
        ax.set_xlabel("Online speedup (×)")
    axes[0].set_ylabel("Relative L1 error (%)")
    fields.legend(
        *axes[0].get_legend_handles_labels(),
        ncols=3,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.965),
        frameon=False,
    )
    fields.text(0.065, 0.08, ref, fontsize=9)
    fields.text(
        0.065,
        0.035,
        "Each panel selects the nondominated settings for its own field error.",
        fontsize=9,
    )
    fig.savefig(OUT / "pareto-sod.png", dpi=180)
    fields.savefig(OUT / "pareto-fields.png", dpi=180)
    with PdfPages(OUT / "pareto-sod.pdf") as pdf:
        pdf.savefig(fig)
        pdf.savefig(fields)
    plt.close("all")


if __name__ == "__main__":
    plot()
