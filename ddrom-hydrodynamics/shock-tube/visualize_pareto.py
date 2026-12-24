"""Render the Sod method fronts and a matched comparison of ringing at both waves."""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from PIL import Image

from benchmark import relative_l1
from compare_manifolds import front_metrics
from compare_sod_references import POINTS, comparison
from visualize_assembly import render as plot_assembly
from continuous_elements import ContinuousModalPOD
from pareto_sod import METHODS, OUT
from pareto_training import sections, spatial_basis
from shock_tube import conserved, exact, primitive, sod_waves
from sod_elements import CompiledDG, rollout
from tune_autoencoder import load_tuned_model

TARGET_PERCENT = 0.30
ELEMENT_SIZE, COORDINATES, REDUCED_STEPS = 32, 8, 1440
WAVE_RADIUS = 0.035
STYLES = {
    "DG": ("Full DG", "#42648f", "s", "--"),
    "POD": ("POD DD-FEM", "#b65816", "^", "-."),
    "AE": ("Autoencoder DD-FEM", "#00756b", "o", "-"),
}
INK = "#192b39"


def plot_fronts(report):
    with POINTS.open(newline="") as stream:
        points = list(csv.DictReader(stream))
    # Require the points file to describe the same campaign as the plotted timings.
    valid = {r["id"]: r for r in report["configurations"] if r["method"] in METHODS and "seconds" in r}
    if len(valid) != len(points) or set(valid) != {p["id"] for p in points}:
        raise ValueError("Configuration IDs changed; rerun compare_sod_references.py")
    for point in points:
        row = valid[point["id"]]
        if (float(point["seconds"]) != row["seconds"]
                or float(point["exact_mean"]) != row["error"]["mean"]):
            raise ValueError("Benchmark changed; rerun compare_sod_references.py")

    groups, fronts = comparison(report, points)
    render_fronts(groups, fronts, OUT / "sod-method-fronts.png",
                  "Sod shock tube   ·   speed versus final field error")


def render_fronts(groups, fronts, path, title):
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(11, 5.3))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.74, bottom=0.22, wspace=0.12)
    fig.suptitle(title, fontsize=17,
                 weight="bold", color=INK, x=0.08, ha="left")
    for ax, (ref, title) in zip(axes, (("exact", "Analytic Riemann solution"),
                                       ("fine", "Fine DG(0) solution")), strict=True):
        ax.set_title(title, loc="left", fontsize=13)
        ax.set(xscale="log", yscale="log", xlabel="Speedup over fine DG(0) (×)")
        ax.axhline(TARGET_PERCENT, color="#697a83", ls=":", lw=1)
        for method, (label, color, marker, line) in STYLES.items():
            measured = groups[method]
            front = fronts[ref][method]
            ax.scatter([p["speedup"] for p in measured], [100 * p["error"][ref] for p in measured],
                       s=10, marker=marker, c=color, alpha=0.20, linewidths=0)
            ax.plot([p["speedup"] for p in front], [100 * p["error"][ref] for p in front],
                    color=color, ls=line, marker=marker, ms=3, lw=1.25,
                    label="Coarse DG" if method == "DG" else label)
            at_target = [p for p in front if 100 * p["error"][ref] <= TARGET_PERCENT]
            if at_target:
                best = min(at_target, key=lambda p: p["seconds"])
                ax.scatter(best["speedup"], 100 * best["error"][ref], marker=marker,
                           s=60, facecolors="white", edgecolors=color, linewidths=1.6, zorder=5)
        ax.grid(axis="y", alpha=0.15)
        ax.spines[["top", "right"]].set_visible(False)
        max_speedup = max(p["speedup"] for points in groups.values() for p in points)
        extra_ticks = [tick for tick in (100, 200, 500, 1000) if tick <= max_speedup]
        ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50, *extra_ticks])
        ax.set_yticks([0.05, 0.1, 0.3, 1, 3, 10])
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    axes[0].set_ylabel("Mean relative L¹ error (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="upper left",
               bbox_to_anchor=(0.07, 0.91), frameon=False)
    fig.text(0.08, 0.05, "Faint markers show measured configurations. Lines join each method’s front. "
             "Open markers are the fastest at or below 0.30%.", fontsize=10)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def wave_metrics(x, times, fields):
    """Measure excess density variation after the contact and shock have separated."""
    left, right, (_, _, contact_speed, _) = sod_waves()
    contact_scores, shock_scores = [], []
    for i in np.flatnonzero(times >= 0.1):
        contact = 0.5 + contact_speed * times[i]
        rho = fields[i, abs(x - contact) < WAVE_RADIUS, 0]
        extra = np.abs(np.diff(rho)).sum() - abs(rho[-1] - rho[0])
        contact_scores.append(float(max(0.0, extra) / (left[0] - right[0])))
        excess, width = front_metrics(x, fields[i], times[i])
        shock_scores.append(float(excess[0]))
    return {
        "contact": contact_scores,
        "shock": shock_scores,
        "mean_contact": float(np.mean(contact_scores)),
        "mean_shock": float(np.mean(shock_scores)),
        "final_shock_width_cells": float(width),
    }


def ringing_case(report):
    """Fit POD on the tuned decoder's own corpus and advance both with equal budgets."""
    selection = json.loads((OUT / "ae-tuning-selection.json").read_text())
    decoder = next(
        g["models"]["selected"]
        for g in selection["geometries"]
        if (g["size"], g["latent_per_field"]) == (ELEMENT_SIZE, COORDINATES)
    )
    families = selection["families"]
    tubes = decoder["spec"]["tubes"]
    snapshots = [
        q
        for family, seed in zip(families, selection["training_seeds"], strict=True)
        for q in sections(tubes // len(families), seed, family)
    ]
    basis = spatial_basis(snapshots, ELEMENT_SIZE, rank=COORDINATES)
    cells = report["common_cells"]
    x = (np.arange(cells) + 0.5) / cells
    times = np.linspace(0, report["end_time"], report["times"])
    fields = {"exact": np.array([exact(x, t) for t in times])}
    initial = conserved(fields["exact"][0])
    rows = {r["id"]: r for r in report["configurations"]}
    baseline = rows[report["baseline_id"]]
    ae_row = rows[f"selected-n{cells}-s{ELEMENT_SIZE}-k{COORDINATES}-t{REDUCED_STEPS}"]
    models = {
        "DG": (CompiledDG(cells, contact=baseline["contact_flux"]), baseline["steps"]),
        "POD": (ContinuousModalPOD(cells, basis), REDUCED_STEPS),
        "AE": (load_tuned_model(cells, ELEMENT_SIZE, COORDINATES), REDUCED_STEPS),
    }
    info = {
        "native_cells": cells,
        "cells_per_element": ELEMENT_SIZE,
        "coordinates_per_field": COORDINATES,
        "training_tubes": tubes,
        "training_families": families,
        "training_seeds": selection["training_seeds"],
        "snapshots_per_tube": selection["times_per_training_tube"],
        "decoder_key": decoder["key"],
        "decoder_settings": decoder["spec"],
        "window_half_width": WAVE_RADIUS,
        "metric_times": times[times >= 0.1].tolist(),
        "methods": {},
    }
    for method, (model, steps) in models.items():
        t, states, budget = rollout(model, initial, steps, len(times), times[-1])
        np.testing.assert_allclose(t, times, rtol=0, atol=1e-14)
        if np.max(np.abs(budget)) >= 1e-10:
            raise ValueError(f"Conservation check failed for {method}")
        fields[method] = primitive(states)
        errors = relative_l1(fields[method][-1], fields["exact"][-1])
        if method in ("DG", "AE"):
            row = baseline if method == "DG" else ae_row
            np.testing.assert_allclose(
                errors,
                [row["error"][k] for k in ("density", "velocity", "pressure")],
                rtol=1e-7,
                atol=1e-12,
            )
        info["methods"][method] = {
            "unknowns": model.encode(initial).size,
            "steps": steps,
            "final_relative_l1": dict(
                zip(("density", "velocity", "pressure"), errors.tolist(), strict=True)
            ),
            "max_abs_balance": float(np.max(np.abs(budget))),
            "ringing": wave_metrics(x, times, fields[method]),
        }
    return x, times, fields, info


def plot_waves(x, times, fields, info):
    fig = plt.figure(figsize=(11.5, 6.6), dpi=105)
    grid = fig.add_gridspec(
        2, 6, left=0.065, right=0.98, top=0.74, bottom=0.11, wspace=1.0, hspace=0.70
    )
    fig.text(
        0.065,
        0.93,
        "Ringing at the Sod contact and shock",
        fontsize=21,
        weight="bold",
        color=INK,
    )
    clock = fig.text(0.98, 0.934, "", ha="right", fontsize=16, color=INK)
    fig.text(
        0.065,
        0.874,
        f"Both reduced models use {info['training_tubes']} training tubes   ·   {info['methods']['AE']['unknowns']:,} unknowns   ·   {REDUCED_STEPS:,} steps",
        color=INK,
        fontsize=12,
    )
    _, _, (_, _, contact_speed, shock_speed) = sod_waves()
    panels = []
    for grid_slot, title, col, limits, front_speed in [
        (grid[0, :2], "Density", 0, (0.06, 1.07), None),
        (grid[0, 2:4], "Velocity", 1, (-0.06, 1.22), None),
        (grid[0, 4:], "Pressure", 2, (0.045, 1.07), None),
        (grid[1, :3], "Density across the contact", 0, (0.24, 0.50), contact_speed),
        (grid[1, 3:], "Density across the shock", 0, (0.11, 0.285), shock_speed),
    ]:
        ax = fig.add_subplot(grid_slot)
        ax.set_title(title, loc="left", fontsize=12, color=INK, pad=6)
        ax.set(
            xlabel="Position along the tube"
            if front_speed is None
            else "Position relative to exact front (fine cells)",
            xlim=(0, 1)
            if front_speed is None
            else (-WAVE_RADIUS * len(x), WAVE_RADIUS * len(x)),
            ylim=limits,
        )
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
        lines = {
            m: ax.plot([], [], color=color, ls=ls, lw=1.9)[0]
            for m, (_, color, _, ls) in STYLES.items()
        }
        lines["exact"] = ax.plot(
            [], [], color=INK, lw=1.2, ls=":", drawstyle="steps-mid"
        )[0]
        panels.append((ax, col, front_speed, limits, lines))
    handles = [
        Line2D(
            [],
            [],
            color=color,
            ls=ls,
            lw=2.2,
            label=label if m != "DG" else "Full DG(0) reference",
        )
        for m, (label, color, _, ls) in STYLES.items()
    ]
    handles.append(Line2D([], [], color=INK, ls=":", label="Exact Riemann"))
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.058, 0.855),
        ncols=4,
        frameon=False,
        fontsize=10,
    )
    pod, ae = (info["methods"][m]["ringing"] for m in ("POD", "AE"))
    fig.text(
        0.065,
        0.020,
        f"Mean density ringing, t = 0.10–0.20       Contact   POD {pod['mean_contact']:.3f}  ·  AE {ae['mean_contact']:.3f}"
        f"       Shock   POD {pod['mean_shock']:.3f}  ·  AE {ae['mean_shock']:.3f}",
        color=INK,
        fontsize=9,
    )
    images = []
    for i, t in enumerate(times):
        clock.set_text(f"t = {t:.3f}")
        for ax, col, speed, limits, lines in panels:
            if speed is None:
                coordinates, use = x, slice(None)
            else:
                coordinates = (x - (0.5 + speed * t)) * len(x)
                use = abs(coordinates) <= WAVE_RADIUS * len(x) + 1
                if t < 0.10:
                    ax.set_ylim(0.06, 1.07)
                else:
                    ax.set_ylim(*limits)
            for method, line in lines.items():
                line.set_data(coordinates[use], fields[method][i, use, col])
        fig.canvas.draw()
        image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        if i == len(times) - 1:
            image.save(OUT / "sod-final.png")
        images.append(image.convert("P", palette=Image.Palette.ADAPTIVE, colors=240))
    images[0].save(
        OUT / "sod.gif",
        save_all=True,
        append_images=images[1:],
        duration=[110] * (len(images) - 1) + [1200],
        loop=0,
        disposal=1,
    )
    plt.close(fig)


def render_results():
    report = json.loads((OUT / "ae-tuning-pareto.json").read_text())
    x, times, fields, info = ringing_case(report)
    with plt.rc_context():
        plt.style.use("default")
        plot_fronts(report)
        plot_assembly(report)
        plot_waves(x, times, fields, info)
    (OUT / "sod-ringing.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )
