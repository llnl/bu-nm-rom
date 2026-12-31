"""Plot the matched passive tracer campaign. Run python -B plot.py.

Within each reference, exact error/runtime ties share one marker (first ID in
lexical order). The membership table keeps every tied ID on its own row.
"""
import csv
from math import ceil, floor, isclose, isfinite, log10
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, NullLocator
import numpy as np

ROOT = Path(__file__).resolve().parent / "results"
INK, MUTED, GRID = "#122D46", "#36536B", "#D5E0EB"
TEAL, ORANGE = "#006F75", "#FF983C"
METHODS = {
    "coarse": ("Coarse FOM", "#152F44", "o"),
    "lspg": ("Joint LSPG", "#0072B2", "s"),
}




CASES = {
    "single": "One plume   ·   64 × 64 cells   ·   80 steps",
    "eight": "Eight plumes   ·   256 × 256 cells   ·   80 steps",
    "long": "Eight plumes   ·   256 × 256 cells   ·   800 steps",
}
REFS = {"fine": "Native RK3", "exact": "Exact transport"}
BASIS = {"pod": "POD", "modal": "Prescribed modes"}
FORMS = [key for key in METHODS if key != "coarse"]
LAYOUTS = {
    ("pod", "layered"): ("Mixed POD", "#007786", "D"),
    ("pod", "uniform"): ("Uniform POD", "#007786", "D"),
    ("modal", "layered"): ("Mixed modes", "#BD4D13", "^"),
    ("modal", "uniform"): ("Uniform modes", "#BD4D13", "^"),
}
LIMIT = .10


def frontier(rows, ref):
    """Use unrounded fractional errors and median times, before plotting in %."""
    eligible = (r for r in rows if float(r[ref]) <= LIMIT)
    best = float("inf")
    for row in sorted(eligible, key=lambda r: (float(r[ref]), float(r["seconds"]), r["id"])):
        elapsed = float(row["seconds"])
        if elapsed < best:
            yield row
            best = elapsed


def read(folder):
    with (folder/"points.csv").open(newline="") as source:
        raw = list(csv.DictReader(source))
    allowed = {"coarse", *(f"{form}-{kind}" for form in FORMS for kind in BASIS)}
    times = [float(r["seconds"]) for r in raw if r["id"] == "fine-fourier"]
    if len(times) != 1 or not isfinite(times[0]) or times[0] <= 0:
        raise ValueError("Expected one Fourier reference")
    rows = []
    for row in raw:
        method = row["method"]
        if method in ("historical", "reference"):
            continue
        if method not in allowed:
            raise ValueError(f"Unknown family {method}")
        seconds = float(row["seconds"])
        if not isfinite(seconds) or seconds <= 0 or not isclose(
                float(row["speedup"]), times[0]/seconds, rel_tol=1.e-10):
            raise ValueError(f"Check the timing of {row['id']}")
        if any(not isfinite(float(row[k])) or float(row[k]) < 0 for k in REFS):
            raise ValueError(f"Check the errors of {row['id']}")
        row["layout"] = ("coarse" if method == "coarse" else
                         "layered" if row["variant"] == "layered" else "uniform")
        rows.append(row)
    if len(rows) != len({r["id"] for r in rows}):
        raise ValueError("Repeated measurement ID")
    return rows


def membership(rows, folder):
    """Record plotted IDs and coincident points, including every excluded target."""
    keys = ["id", "method", "variant", "layout", "b", "rank", "top_b", "top_rank",
            "patches", "dofs", "seconds", "speedup", *REFS]
    for ref in REFS:
        for group in ("family", "layout"):
            key = ref + "_" + group
            keys.append(key)
            buckets = {}
            for r in rows:
                subset = (r["method"], r["layout"] if group == "layout" else None)
                buckets.setdefault(subset, []).append(r)
            for subset in buckets.values():
                first = {(float(r[ref]), float(r["seconds"])): r["id"]
                         for r in frontier(subset, ref)}
                for r in subset:
                    representative = first.get((float(r[ref]), float(r["seconds"])))
                    r[key] = ("over 10%" if float(r[ref]) > LIMIT else
                              "dominated" if representative is None else
                              "front" if r["id"] == representative else
                              "tie with " + representative)
    with (folder/"fronts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, keys, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def ticks(low, high, scale):
    """Common log ticks across panels, with enough labels for a narrow range."""
    return [float(f"{value:g}") for power in range(floor(log10(low)), ceil(log10(high))+1)
            for step in scale if low <= (value := step*10**power) <= high]


def axes_style(ax, xmin, bounds):
    if xmin > 0:
        ax.set_xscale("log")
        scale = (1, 2, 3, 5, 7) if xmin >= 1 else (1, 2, 5) if xmin >= .06 else (1, 3)
        xs = ticks(xmin, 10, scale)
        ax.set_xticks(xs, [f"{x:g}" for x in xs])
    ax.set_xlim(xmin, 10)
    ax.set_yscale("log")
    ys = ticks(*bounds, (1, 1.5, 2, 3, 5, 7))
    ax.set_yticks(ys, [f"{y:g}×" for y in ys])
    ax.set_ylim(*bounds)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_locator(NullLocator())
        axis.set_minor_formatter(NullFormatter())
    ax.grid(color=GRID, lw=.7, alpha=.85)
    ax.set_axisbelow(True)
    ax.axhline(1, color="#768D9D", dashes=(4, 3), lw=1.15)
    for side in ax.spines.values():
        side.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=10.5, length=0, pad=5)


def legend_mark(description, mixed=True, coarse=False):
    name, color, marker = description
    return Line2D([], [], label=name, marker=marker, markersize=7.2, color=color,
                  markeredgewidth=.85 if mixed else 1.45,
                  markerfacecolor=color if mixed else "white",
                  markeredgecolor="white" if mixed else color,
                  linewidth=2.1 if coarse else 1.8, ls="-" if mixed else "--")


def draw(ax, rows, ref, style, layout=None):
    _, color, marker = style
    front = list(frontier(rows, ref))
    if not front:
        return False
    x = [100*float(r[ref]) for r in front]
    y = [float(r["speedup"]) for r in front]
    coarse = layout == "coarse"
    ax.plot(x, y, color=color, lw=2 if coarse else 1.65,
            ls="--" if layout == "uniform" else "-", zorder=4 if coarse else 2)
    for group in ("uniform", "layered", "coarse"):
        which = [i for i, r in enumerate(front) if r["layout"] == group]
        if not which:
            continue
        hollow = group == "uniform"
        ax.plot([x[i] for i in which], [y[i] for i in which], ls="none",
                marker=marker, markersize=5 if coarse else 6, clip_on=False,
                markerfacecolor="white" if hollow else color,
                markeredgecolor=color if hollow else "white",
                markeredgewidth=1.35 if hollow else .65, zorder=5 if coarse else 3)
    return True


def panels(rows, facet):
    yield METHODS["coarse"], "coarse", [r for r in rows if r["method"] == "coarse"]
    for (kind, layout), style in LAYOUTS.items():
        yield style, layout, [r for r in rows if r["method"] == "lspg-"+kind
                              and r["layout"] == layout]


def figure(rows, folder):
    case = folder.name
    title = "Joint LSPG Pareto fronts"
    facets = {m: METHODS[m][0] for m in FORMS}
    height = 5.9
    fig, axes = plt.subplots(len(facets), 2, figsize=(13, height), sharey=True, squeeze=False)
    fig.subplots_adjust(left=.087, right=.973, top=1-1.86/height, bottom=.91/height,
                        wspace=.092, hspace=.46)
    fig.text(.043, 1-.43/height, title, size=22, weight="bold", color=INK)
    fig.text(.966, 1-.41/height, CASES[case], size=14, ha="right", color=MUTED)
    subtitle = "Mixed layouts use smaller patches below 4 m. Modes are prescribed Legendre polynomials."
    fig.text(.045, 1-.79/height, subtitle, size=12, color=MUTED)
    fig.text(.967, 1-.79/height, "Relative error ≤ 10%", size=12, color=INK,
             weight="bold", ha="right")
    labels = [legend_mark(style, layout != "uniform", layout == "coarse")
              for style, layout, _ in panels(rows, next(iter(facets)))]
    fig.legend(handles=labels, ncol=len(labels), frameon=False, loc="upper center",
               bbox_to_anchor=(.51, 1-.91/height), fontsize=11.5, labelcolor=INK,
               columnspacing=1.45, handletextpad=.55, handlelength=1.9)

    speeds = [float(r["speedup"]) for r in rows if min(float(r[ref]) for ref in REFS) <= LIMIT]
    bounds = min(.8, min(speeds)*.83), max(1.2, max(speeds)*1.22)
    for col, (ref, refname) in enumerate(REFS.items()):
        xmin = min(100*float(r[ref]) for r in rows) * .78
        for index, (facet, label) in enumerate(facets.items()):
            ax = axes[index, col]
            axes_style(ax, xmin, bounds)
            missing = []
            total = excluded = 0
            for style, layout, subset in panels(rows, facet):
                if not draw(ax, subset, ref, style, layout):
                    missing.append(style[0])
                total += len(subset)
                excluded += sum(float(r[ref]) > LIMIT for r in subset)
            ax.set_title(f"{label}   /   {refname}", loc="left", pad=9, fontsize=13.3,
                         weight="bold", color=INK)
            ax.set_title(f"{excluded} of {total} excluded", loc="right", pad=9,
                         color=MUTED, fontsize=10)
            if missing:
                ax.text(.018, .965, "No point in range\n"+", ".join(missing), transform=ax.transAxes,
                        va="top", color=MUTED, size=9, zorder=8,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=.94))
            if not col:
                ax.set_ylabel("Speedup over fine FOM", size=12, color=INK, labelpad=7)
            if index == len(facets)-1:
                ax.set_xlabel("Relative space–time error (%)", size=12, color=INK, labelpad=7)
    fig.text(.087, .16/height,
             "Lower error is to the left. Faster solves are higher. The horizontal dashed line marks the fine Fourier solver.",
             color=MUTED, size=11.3)
    fig.savefig(folder/"fronts.png", dpi=145)
    plt.close(fig)


CORAL = "#B73227"
BLUE = "#365AA4"


def coverage():
    figure, axes = plt.subplots(len(CASES), 2, figsize=(13, 9.4 if len(CASES)==3 else 7.8), sharey=True)
    figure.subplots_adjust(left=.09, bottom=.109, right=.962, top=.793,
                           wspace=.085, hspace=.50)
    figure.text(.046,.935,"Does joint LSPG beat every coarse grid?",fontsize=22,
                color=INK, weight="bold")
    figure.text(.047,.891,"Each column of markers compares one coarse point with a more accurate mixed POD solve.",
                fontsize=12, color=MUTED)
    figure.text(.963,.891,"Relative error ≤ 10%",fontsize=12, color=INK, ha="right", weight="bold")
    labels = [("o", TEAL,"Primary median"),("D",BLUE,"Independent median"),
              ("X",CORAL,"Miss or unconfirmed timing")]
    figure.legend(handles=[Line2D([],[],color=c, marker=m, linestyle="none", markersize=8,
                          label=label) for m,c,label in labels], loc="center left",
                  bbox_to_anchor=(.039,.852), frameon=False, ncol=3, fontsize=11, labelcolor=INK)
    figure.text(.963,.852,"Above 1× is faster",color=MUTED,ha="right",va="center",fontsize=11)
    limits = [1.]
    titles = ["One plume · 80 steps","Eight plumes · 80 steps","Eight plumes · 800 steps"]
    for i,key in enumerate(CASES):
        with (ROOT / key / "review.csv").open() as stream:
            rows = [a for a in csv.DictReader(stream) if a["method"]=="lspg-pod"
                    and a["scope"]=="layered"]
        for j,(ref,label) in enumerate(REFS.items()):
            ax = axes[i,j]
            group = sorted((r for r in rows if r["field"]==ref),key=lambda r:float(r["control_error"]))
            x = np.arange(len(group))
            good = 0
            for n,r in enumerate(group):
                v = float(r["nine_ratio"])
                limits.append(v)
                if r["nine_win"]!="True":
                    ax.scatter(n,v,marker="X",s=63,color=CORAL,zorder=4)
                    continue
                w = float(r["repeat_ratio"])
                ok = r["verified"]=="True"
                limits.append(w)
                good += ok
                ax.plot([n-.11,n+.11],[v,w],lw=1,color="#A1B6C5",zorder=2)
                ax.scatter(n-.11,v,marker="o",s=45,edgecolor="white",linewidth=.6,color=TEAL,zorder=4)
                ax.scatter(n+.11,w,marker="D" if ok else "X",s=41 if ok else 65,
                           edgecolor="white",linewidth=.6,color=BLUE if ok else CORAL,zorder=5)
            ax.set_axisbelow(True)
            ax.axhline(1,lw=1.4,ls=(0,(4,3)),c=INK)
            ax.grid(axis="y",color=GRID,lw=.9)
            ax.set_xlim(-.65,len(x)-.35)
            ax.set_xticks(x,[f'{float(r["control_error"])*100:.3g}' for r in group],
                          rotation=40, ha="right", rotation_mode="anchor")
            ax.tick_params(labelsize=9.4,length=0,pad=5,colors=MUTED)
            ax.spines[["right","top","left","bottom"]].set_visible(False)
            ax.set_title(f'{titles[i]}   /   {label}',loc="left",pad=11,color=INK,
                         fontsize=12.2,weight="bold")
            ax.set_title(f'{good}/{len(group)} confirmed',loc="right",pad=11,color=TEAL if good==len(group) else CORAL,
                         fontsize=10.3)
            if not j:
                ax.set_ylabel("Coarse time / POD time",size=10.8,labelpad=8,color=INK)
    low,high = min(limits),max(limits)
    bottom = min(.85,low-.05)
    top = max(1.25,high+.08)
    axes[0,0].set_ylim(bottom,top)
    figure.text(.525,.045,"Coarse relative error (%)    ·    Controls ordered by error within each panel",
                ha="center",fontsize=11.2,color=INK)
    figure.savefig(ROOT/"coverage.png",dpi=145)
    plt.close(figure)


if __name__ == "__main__":
    for case in CASES:
        folder = ROOT / case
        rows = read(folder)
        membership(rows, folder)
        figure(rows, folder)
    coverage()
