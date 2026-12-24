"""Render the three trajectories used in the README's opening comparison."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from benchmark_quadrants import field_errors
from euler2d import solve
from two_rate_study import DG, POD, RESULTS, initial, run

CASE = "shock_638060"
FRAMES = 25
END = 0.25
SETTINGS = [("Full DG", 512, 1152), (DG, 384, 576), (POD, 456, 576)]
COLORS = ["#202d39", "#bc571c", "#196baa"]
STYLES = ["-", "--", ":"]


def trajectories():
    _, mesh, steps = SETTINGS[0]
    full, budget = solve(initial(CASE, mesh), None, 1, steps, FRAMES, END)
    np.testing.assert_allclose(budget, 0, atol=1e-10)
    densities = [full[..., 0].astype(np.float32)]
    errors = []
    audit = json.loads((RESULTS / "two-rate-worst-error.json").read_text())["audit"]
    for method, mesh, steps in SETTINGS[1:]:
        setting = {"method": method, "mesh": mesh, "steps": steps}
        if method == POD:
            setting["threshold"] = 0.08
        fields = run(CASE, setting, frames=FRAMES)
        relative = np.array(
            [field_errors(q, ref) for q, ref in zip(fields, full, strict=True)]
        )
        (record,) = (
            r
            for r in audit
            if r["case"] == CASE and all(r[k] == v for k, v in setting.items())
        )
        np.testing.assert_allclose(
            relative[-1], record["field_errors"], rtol=2e-10, atol=5e-13
        )
        densities.append(fields[..., 0].astype(np.float32))
        errors.append(100 * relative.mean(axis=1))
        del fields
    return densities, errors


def render(densities, errors):
    times = np.linspace(0, END, FRAMES)
    side = densities[0].shape[-1]
    centers = (np.arange(side) + 0.5) / side
    row = side // 2
    vmin = min(rho.min() for rho in densities)
    vmax = max(rho.max() for rho in densities)
    fig = plt.figure(figsize=(10.2, 6.1), dpi=100)
    fig.subplots_adjust(left=0.068, right=0.975, top=0.85, bottom=0.09)
    grid = fig.add_gridspec(2, 1, height_ratios=(1.55, 1), hspace=0.47)
    maps = grid[0].subgridspec(1, 4, width_ratios=(1, 1, 1, 0.035), wspace=0.14)
    plots = grid[1].subgridspec(1, 2, width_ratios=(1.3, 1), wspace=0.25)
    cut = fig.add_subplot(plots[0])
    error = fig.add_subplot(plots[1])
    fig.text(
        0.068, 0.95, f"Four-quadrant interaction · {CASE}", weight="bold", fontsize=18
    )
    clock = fig.text(0.965, 0.95, "", ha="right", fontsize=14)
    images, profiles, traces = [], [], []
    for i, (method, mesh, steps) in enumerate(SETTINGS):
        ax = fig.add_subplot(maps[i])
        im = ax.imshow(
            densities[i][0],
            origin="lower",
            extent=(0, 1, 0, 1),
            vmin=vmin,
            vmax=vmax,
            cmap="viridis",
            interpolation="nearest",
        )
        images.append(im)
        ax.axhline(centers[row], color="white", lw=1, ls="--")
        ax.set(
            title=f"{method}\n{mesh}² mesh · {steps:,} steps",
            xticks=[0, 0.5, 1],
            yticks=[0, 0.5, 1],
        )
        ax.tick_params(labelsize=9, labelleft=i == 0)
        if i == 0:
            ax.set_ylabel("y")
        (line,) = cut.plot(
            centers,
            densities[i][0, row],
            STYLES[i],
            color=COLORS[i],
            lw=2,
            label=method,
        )
        profiles.append(line)
        if i:
            (trace,) = error.plot(
                [],
                [],
                STYLES[i],
                lw=2,
                color=COLORS[i],
                marker="o",
                markevery=[-1],
                markersize=4,
                label=method,
            )
            traces.append(trace)
    bar = fig.colorbar(images[0], cax=fig.add_subplot(maps[3]))
    bar.ax.yaxis.set_ticks_position("left")
    bar.ax.set_title("ρ")
    cut.set(
        title=f"Density along the dashed cut (y = {centers[row]:.3f})",
        xlabel="x",
        ylabel="Density",
        xlim=(0, 1),
        ylim=(0, vmax * 1.04),
    )
    error.set(
        title="Error against full DG",
        xlabel="Simulation time",
        ylabel="Mean relative L¹ error (%)",
        xlim=(0, END),
        ylim=(0, np.max(errors) * 1.12),
    )
    for ax in (cut, error):
        ax.grid(alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    handles, labels = cut.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="center",
        bbox_to_anchor=(0.5, 0.405),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    frames = []
    for t, time in enumerate(times):
        clock.set_text(f"t = {time:.4f}")
        for i, rho in enumerate(densities):
            images[i].set_data(rho[t])
            profiles[i].set_ydata(rho[t, row])
        for line, history in zip(traces, errors, strict=True):
            line.set_data(times[: t + 1], history[: t + 1])
        fig.canvas.draw()
        frames.append(
            Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        )
    plt.close(fig)
    frames[0].save(
        RESULTS / "two-rate-dg-comparison.gif",
        save_all=True,
        append_images=frames[1:],
        duration=[180] * (FRAMES - 1) + [1400],
        loop=0,
    )


if __name__ == "__main__":
    render(*trajectories())
