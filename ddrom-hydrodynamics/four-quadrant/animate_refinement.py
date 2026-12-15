"""Show the shock junction, a shock profile and ringing during the global solve."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from animate import ROOT, gradient, save_frames
from refine_shocks import spatial_variation


def main():
    report = json.loads((ROOT / "results/selected.json").read_text())
    with np.load(ROOT / "runs/selected.npz") as archive:
        keys = ["refined", "full", "raw64", report["selected_model"]]
        rho = [archive[k] for k in keys]
        time = archive["time"]
    names = [
        "Refined DG",
        "Full DG (128²)",
        "Original AE · 64 cases",
        "Revised AE · 64 cases",
    ]
    colors = ["#27323e", "#ad3b4f", "#a2651d", "#007f78"]
    styles = [":", "--", "-.", "-"]
    fig = plt.figure(figsize=(12, 6.4), dpi=100)
    top = fig.add_gridspec(
        1, 4, left=0.06, right=0.90, top=0.85, bottom=0.49, wspace=0.23
    )
    bottom = fig.add_gridspec(
        1, 2, left=0.08, right=0.94, top=0.36, bottom=0.10, wspace=0.25
    )
    fig.text(
        0.06,
        0.95,
        "Suppressing ringing in the four-shock interaction",
        fontsize=18,
        weight="bold",
    )
    clock = fig.text(0.06, 0.895, "", fontsize=10)
    maps = []
    for i, (field, title) in enumerate(zip(rho, names)):
        ax = fig.add_subplot(top[i])
        maps.append(
            ax.imshow(
                gradient(field[0]),
                origin="lower",
                extent=(0, 1, 0, 1),
                vmin=0,
                vmax=4.2,
                cmap="cividis",
                interpolation="nearest",
            )
        )
        ax.set(
            xlim=(0.17, 0.72),
            ylim=(0.17, 0.72),
            title=title,
            xticks=[0.2, 0.4, 0.6],
            yticks=[0.2, 0.4, 0.6],
            xlabel="x",
            ylabel="y" if i == 0 else "",
        )
        ax.title.set_fontsize(11)
    fig.colorbar(
        maps[0], cax=fig.add_axes([0.92, 0.545, 0.012, 0.24]), label="log(1 + |∇ρ|)"
    )
    cut = fig.add_subplot(bottom[0])
    n = rho[0].shape[-1]
    x = (np.arange(n) + 0.5) / n
    j = int(0.92 * n)
    cut.set(
        xlim=(0.22, 0.54),
        ylim=(0.49, 1.59),
        xlabel="x",
        ylabel="Density",
        title=f"Upper shock profile at y = {x[j]:.3f}",
    )
    lines = [
        cut.plot([], [], c=c, ls=s, lw=1.7, label=name)[0]
        for c, s, name in zip(colors, styles, names)
    ]
    area = fig.add_subplot(bottom[1])
    curves = [100 * spatial_variation(field, rho[0]) for field in rho[1:]]
    area.set(
        xlim=(0, time[-1]),
        ylim=(0, max(max(v) for v in curves) * 1.12),
        xlabel="Time",
        ylabel="Excess variation (%)",
        title="Density variation above refined DG in the central square",
    )
    traces = [
        area.plot([], [], c=c, ls=s, lw=1.8, label=name)[0]
        for c, s, name in zip(colors[1:], styles[1:], names[1:])
    ]
    for ax in [cut, area]:
        ax.grid(alpha=0.16)
        ax.legend(loc="upper left", fontsize=7)
        ax.title.set_fontsize(10)
    speed = report["methods"][report["selected_model"]]["speedup"]

    def draw(i):
        clock.set_text(
            f"Central interaction close-up     ·     t = {time[i]:.3f}     ·     Limited AE runs {speed:.2f}× faster than 128² DG"
        )
        for im, line, field in zip(maps, lines, rho):
            im.set_data(gradient(field[i]))
            line.set_data(x, field[i, j])
        for trace, v in zip(traces, curves):
            trace.set_data(time[: i + 1], v[: i + 1])

    save_frames(fig, len(time), draw, "ringing-comparison", 135)


if __name__ == "__main__":
    main()
