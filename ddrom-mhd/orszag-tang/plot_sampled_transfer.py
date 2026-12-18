"""Draw one speed–accuracy frontier per solver using repeated measurements."""
import csv
from pathlib import Path

from ot_labels import POD, AUTOENCODER
from report_magnetic import frontier
from score_sampled_transfer import REPORT
from score_transfer import ATHENA, FAMILIES


def curves(rows):
    """Retain all native controls and only eligible, replicated DDFEM trials."""
    groups = {family: [] for family in FAMILIES}
    for row in rows:
        if int(row["runs"]) != 3 or row["pattern"] in ("reference", "full"):
            continue
        family = row["family"]
        if family != ATHENA and str(row["eligible"]) != "True":
            continue
        groups[family].append({k: float(row[k]) for k in ("cpu", "error", "speedup")})
    return {family: sorted(frontier(points), key=lambda r: r["speedup"])
            for family, points in groups.items()}


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator, PercentFormatter

    with (REPORT / "sampled_all.csv").open() as stream:
        data = curves(csv.DictReader(stream))
    if not all(data.values()):
        raise ValueError("Run the complete three-replicate benchmark before plotting")
    colors = {ATHENA: "#126653", POD: "#205AB0", AUTOENCODER: "#BD4A0D"}
    markers = {ATHENA: "D", POD: "s", AUTOENCODER: "o"}
    ink, gray = "#142B40", "#496075"
    fig, ax = plt.subplots(figsize=(10.6, 6.55), facecolor="white")
    fig.subplots_adjust(left=.101, bottom=.188, right=.967, top=.838)
    fig.text(.101, .93, "Orszag–Tang MHD", fontsize=21, weight="bold", color=ink)
    fig.text(.101, .877, "6 × 6 vortex array   /   t = 1   /   Frozen models trained on 1 × 1 and 3 × 3 domains",
             fontsize=11.3, color=gray)
    ax.set_xscale("log")
    ticks = [50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500]
    ax.set_xticks(ticks, [f"{x:,}×" for x in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(45, 1575)
    ax.set_ylim(18, 34)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.tick_params(axis="both", which="major", length=0, pad=8, labelsize=10.5, colors=gray)
    ax.spines[["top", "right"]].set_visible(False)
    for edge in ["left", "bottom"]:
        ax.spines[edge].set_color("#BCCAD3")
    ax.grid(axis="y", color="#DFE6EB", linewidth=.85)
    ax.set_axisbelow(True)
    for family, points in data.items():
        ax.plot([r["speedup"] for r in points], [100*r["error"] for r in points],
                color=colors[family], label=family, marker=markers[family],
                linewidth=2.05, markersize=7.2, markeredgewidth=1, markeredgecolor="white",
                linestyle="--" if family == AUTOENCODER else "-")
    ax.set_ylabel("Relative state error", fontsize=12, color=ink, labelpad=8)
    ax.set_xlabel("CPU speedup over 3072² Athena++  (log scale)", fontsize=12,
                  color=ink, labelpad=12)
    ax.legend(loc="upper left", labelcolor=ink, fontsize=11.5, frameon=False,
              handlelength=2.7, borderaxespad=1.0, labelspacing=.7)
    ax.text(.97, .07, "Lower error and higher speedup  ↘", transform=ax.transAxes,
            fontsize=10.5, color=gray, ha="right")
    fig.text(.101, .035, "Each curve shows the best measured trade-offs for one solver.   "
             "Median of three runs · 12 OpenMP threads", fontsize=9.6, color=gray)
    out = Path("figures/pareto.png")
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=195)
    plt.close(fig)


if __name__ == "__main__":
    plot()
