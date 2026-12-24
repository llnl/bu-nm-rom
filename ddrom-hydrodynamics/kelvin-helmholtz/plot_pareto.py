"""Plot the completed cases and per-family fronts from the archived score table."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


FAMILIES = {
    "coarse_fem": ("Coarse FEM", "#52525b", "s"),
    "pod": ("POD DD-FEM", "#1665af", "o"),
    "autoencoder": ("AE DD-FEM", "#bb4c26", "^"),
}


def front(points):
    """Return points for which no other point is at least as good on both axes."""
    return sorted(p for p in points if not any(
        q[0] <= p[0] and q[1] >= p[1] and (q[0] < p[0] or q[1] > p[1]) for q in points
    ))


def plot(source, output, metric):
    with source.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row["status"] == "completed" and row["family"] in FAMILIES]
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True, layout="constrained")
    counts = {}
    for field, axis in zip(("velocity", "vorticity"), axes):
        for family, (label, color, marker) in FAMILIES.items():
            points = [(float(row[f"{field}_{metric}_percent"]),
                       float(row["speedup_vs_fine_fem"]), row["id"])
                      for row in rows if row["family"] == family]
            if not points or any(x <= 0 or y <= 0 or not math.isfinite(x + y) for x, y, _ in points):
                raise ValueError(f"Expected positive, finite points for {family} and {field}")
            kept = front(points)
            counts[field, family] = tuple(point[2] for point in kept)
            axis.scatter(*zip(*(p[:2] for p in points)), color=color, marker=marker,
                         alpha=.22, s=18, linewidths=0)
            axis.plot(*zip(*(p[:2] for p in kept)), color=color, marker=marker, lw=1.55,
                      ms=4.5, label=label)
        axis.set(xscale="log", yscale="log", title=field.capitalize(), xlabel="Relative error (%)")
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:g}"))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:g}×"))
        axis.grid(True, which="major", alpha=.22)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Speedup over fine FEM")
    axes[1].legend(loc="lower right", framealpha=.94, fontsize=9)
    figure.savefig(output, dpi=165)
    plt.close(figure)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--metric", choices=("space_time", "peak"), default="space_time")
    args = parser.parse_args()
    plot(args.scores, args.output, args.metric)


if __name__ == "__main__":
    main()
