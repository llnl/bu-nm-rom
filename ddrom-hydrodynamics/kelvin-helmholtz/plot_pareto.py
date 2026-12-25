"""Plot measured Pareto fronts or animate a minimum speedup across the full data."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from PIL import Image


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


def animate(figure, axes, fronts, output):
    """At each speedup threshold, identify the least-error measured configurations."""
    figure.set_size_inches(11, 5.1)
    figure.set_dpi(100)
    figure.subplots_adjust(top=.81, left=.08, right=.98, bottom=.26, wspace=.12)
    heading = figure.text(.025, .93, "", fontsize=15, weight="bold", color="#006a65")
    figure.text(.975, .93, "Lowest error at or above the minimum speedup",
                ha="right", fontsize=12, color="#142e3b")
    # Use the same guide positions across both domain widths and timing campaigns.
    limits = (1, 5, 10, 15, 20, 30, 40, 50, 75, 100, 125, 150, 170, 190,
              200, 210, 225, 250, 300, 350, 375)
    fastest = max(speed for points in fronts.values() for _, speed, _ in points)
    scale = 10 ** (math.floor(math.log10(fastest)) - 2)
    thresholds = [value * scale for value in limits if value * scale <= fastest]
    axes[0].set_ylim(bottom=min(.8 * thresholds[0], axes[0].get_ylim()[0]))
    guides, callouts = [], []
    for axis, field in zip(axes, ("velocity", "vorticity")):
        axis.set_autoscale_on(False)
        guides.append(axis.axhline(1, color="#006a65", lw=1.2, ls="--"))
        for i, (family, (label, color, marker)) in enumerate(FAMILIES.items()):
            highlight, = axis.plot([], [], marker=marker, markersize=11, color=color,
                                   markerfacecolor="none", markeredgewidth=1.6, zorder=5)
            x = (i + .5) / len(FAMILIES)
            axis.text(x, -.32, label, ha="center", transform=axis.transAxes,
                      color=color, weight="bold", fontsize=10)
            value = axis.text(x, -.405, "", ha="center", transform=axis.transAxes,
                              color=color, fontsize=11)
            callouts.append((fronts[field, family], highlight, value))

    frames = []
    for minimum in thresholds:
        heading.set_text(f"Minimum speedup   {minimum:g}×")
        for line in guides:
            line.set_ydata([minimum, minimum])
        for points, highlight, value in callouts:
            # Fronts are sorted by error. Never interpolate a timing between cases.
            match = next((p for p in points if p[1] >= minimum), None)
            highlight.set_visible(match is not None)
            if match is None:
                value.set_text("—")
            else:
                error, speed, _ = match
                highlight.set_data([error], [speed])
                value.set_text(f"{error:.3g}%")
        figure.canvas.draw()
        rgba = Image.frombuffer("RGBA", figure.canvas.get_width_height(), figure.canvas.buffer_rgba())
        frame = rgba.convert("RGB")
        if not frames:
            palette = frame.quantize()
        frames.append(frame.quantize(palette=palette, dither=Image.Dither.NONE))
    frames[0].save(output, save_all=True, append_images=frames[1:], loop=0,
                   duration=[650] * (len(frames) - 1) + [1600])


def plot(source, output, metric):
    with source.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row["status"] == "completed" and row["family"] in FAMILIES]
    gif = Path(output).suffix.lower() == ".gif"
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True,
                                layout=None if gif else "constrained")
    fronts = {}
    for field, axis in zip(("velocity", "vorticity"), axes):
        for family, (label, color, marker) in FAMILIES.items():
            points = [(float(row[f"{field}_{metric}_percent"]),
                       float(row["speedup_vs_fine_fem"]), row["id"])
                      for row in rows if row["family"] == family]
            if not points or any(x <= 0 or y <= 0 or not math.isfinite(x + y) for x, y, _ in points):
                raise ValueError(f"Expected positive, finite points for {family} and {field}")
            kept = front(points)
            fronts[field, family] = kept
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
    if gif:
        animate(figure, axes, fronts, output)
    else:
        axes[1].legend(loc="lower right", framealpha=.94, fontsize=9)
        figure.savefig(output, dpi=165)
    plt.close(figure)
    return {key: tuple(point[2] for point in values) for key, values in fronts.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--metric", choices=("space_time", "peak"), default="space_time")
    args = parser.parse_args()
    plot(args.scores, args.output, args.metric)


if __name__ == "__main__":
    main()
