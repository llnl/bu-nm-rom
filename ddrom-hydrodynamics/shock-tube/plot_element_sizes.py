"""Display measured tradeoffs for the redesigned and enlarged local elements."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from pareto_sod import OUT, frontier
from plot_pareto import STYLES


def size_rows(rows, method, enriched):
    selected = []
    for r in rows:
        if not (
            r["variant"] == "continuous"
            and r["method"] == method
            and r["steps"] == 720
            and r["native_cells"] == 4096
            and r["corpus"] == "targeted64"
        ):
            continue
        size = r["block_size"]
        if enriched and size < 16:
            continue
        groups = size // 16 if enriched else 1
        if (method == "POD" and r["rank"] == 2 * groups) or (
            method == "AE" and r["submeans"] == groups
        ):
            selected.append(r)
    return sorted(selected, key=lambda r: r["block_size"])


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dfe6ea", linewidth=0.7)
    ax.set_axisbelow(True)


def plot():
    data = json.loads((OUT / "element-size-pareto.json").read_text())
    rows = [r for r in data["configurations"] if "seconds" in r]
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": "#203440",
            "axes.labelcolor": "#203440",
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.8))
    fig.subplots_adjust(left=0.065, right=0.98, top=0.70, bottom=0.22, wspace=0.33)
    fig.text(
        0.065,
        0.92,
        "How many fine cells should one learned element span?",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.065, 0.82, "4,096-cell Sod tube   ·   720 steps   ·   64 local training tubes"
    )
    for ax, (key, enriched, title, ylabel) in zip(
        axes,
        [
            ("error", False, "Fixed local dimension", "Mean relative L1 error (%)"),
            ("seconds", False, "Cost at fixed local dimension", "Online runtime (ms)"),
            ("error", True, "Fixed global unknown count", "Mean relative L1 error (%)"),
        ],
        strict=True,
    ):
        for method in ("POD", "AE"):
            name, color, marker = STYLES[method]
            pts = size_rows(rows, method, enriched)
            y = [
                100 * r["error"]["mean"] if key == "error" else 1000 * r[key]
                for r in pts
            ]
            ax.plot(
                [r["block_size"] for r in pts],
                y,
                color=color,
                marker=marker,
                label=name,
                lw=2,
            )
        ticks = [16, 32, 64] if enriched else [4, 8, 16, 32, 64]
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks, labels=[str(t) for t in ticks])
        ax.set(title=title, xlabel="Fine cells per learned element", ylabel=ylabel)
        style(ax)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.88),
        ncols=2,
        frameon=False,
    )
    fig.text(
        0.065,
        0.08,
        "Left and middle: two POD coordinates or one autoencoder mean per field and element.   Right: 1,536 POD or 768 autoencoder unknowns.",
        fontsize=9,
    )
    fig.savefig(OUT / "element-size-study.png", dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.72, bottom=0.21, wspace=0.22)
    fig.text(
        0.075,
        0.93,
        "Sod speed–accuracy fronts after changing the element traces",
        fontsize=17,
        weight="bold",
    )
    for ax, method in zip(axes, ("POD", "AE"), strict=True):
        series = [
            (
                "Full DG",
                [r for r in rows if r["method"] == "DG"],
                STYLES["DG"][1],
                "o",
                "-",
            ),
            (
                "Previous DD-FEM",
                [
                    r
                    for r in rows
                    if r["method"] == method and r["variant"] == "previous"
                ],
                "#8a8e90",
                None,
                "--",
            ),
            (
                "Revised DD-FEM",
                [
                    r
                    for r in rows
                    if r["method"] == method and r["variant"] == "continuous"
                ],
                STYLES[method][1],
                STYLES[method][2],
                "-",
            ),
        ]
        if method == "AE":
            series.append(
                (
                    "Learned gate off",
                    [r for r in rows if r["method"] == "Control"],
                    "#795a88",
                    None,
                    ":",
                )
            )
        for name, pool, color, marker, ls in series:
            pts = frontier(pool, "mean")
            ax.plot(
                [r["speedup"] for r in pts],
                [100 * r["error"]["mean"] for r in pts],
                color=color,
                marker=marker,
                ls=ls,
                markersize=3.2,
                lw=1.35,
                label=name,
            )
        ax.set(
            xscale="log",
            yscale="log",
            title=STYLES[method][0],
            xlabel="Online speedup vs. reference DG (×)",
        )
        ax.set_ylabel("Mean relative L1 error (%)")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=18))
            axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            axis.set_minor_formatter(NullFormatter())
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        style(ax)
    fig.text(
        0.075,
        0.82,
        "Only nondominated settings within each displayed series   ·   lower error and higher speedup are better",
    )
    fig.text(
        0.075,
        0.07,
        f"1× = {1000 * data['baseline_seconds']:.1f} ms for 4,096-cell DG(0) at 2,160 steps. All methods return 41 full-field outputs.",
        fontsize=9,
    )
    fig.savefig(OUT / "element-size-pareto.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    plot()
