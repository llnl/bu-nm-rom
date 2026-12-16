"""Compare the two improved Sod elements at the shock and the contact."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from shock_tube import sod_waves

ROOT = Path(__file__).resolve().parent
INK = "#273847"
RED = "#9d5345"
TEAL = "#006c70"


def main():
    info = json.loads((ROOT / "results/element-comparison.json").read_text())
    choice = info["selection"]["choices"]
    with np.load(ROOT / "runs/sod-elements.npz") as data:
        t, x = data["time"], data["x"]
        rho = {
            key: data[key][..., 0]
            for key in [
                "exact",
                "full_contact",
                "legacy_pod",
                "legacy_gate",
                *choice.values(),
            ]
        }
    fig = plt.figure(figsize=(11.8, 6.1), dpi=100)
    gs = fig.add_gridspec(
        2, 3, left=0.075, right=0.975, top=0.79, bottom=0.11, wspace=0.42, hspace=0.65
    )
    fig.text(
        0.055,
        0.94,
        "Tracking the Sod shock and contact",
        fontsize=19,
        weight="bold",
        color=INK,
    )
    clock = fig.text(0.055, 0.87, "", fontsize=11, color=INK)
    full = fig.add_subplot(gs[0, 0])
    full.set(
        xlim=(0, 1),
        ylim=(0.08, 1.05),
        xlabel="x",
        ylabel="Density",
        title="Entire tube",
    )
    full.plot([], [], color=INK, lw=1.7, label="Exact")
    full.plot([], [], color=TEAL, lw=1.1, ls="--", label="Revised autoencoder")
    full.legend(frameon=False, fontsize=8)
    contact = fig.add_subplot(gs[1, 0])
    shock_axes = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])]
    contact.set(
        xlim=(-70, 70),
        ylim=(0.23, 0.46),
        xlabel="Fine cells from exact contact",
        ylabel="Density",
        title="Contact discontinuity",
    )
    styles = {
        "exact": (INK, ":"),
        "full": ("#888888", "-"),
        "before": (RED, "--"),
        "after": (TEAL, "-"),
    }
    panels = []
    for ax, old, new, title in zip(
        shock_axes,
        ["legacy_pod", "legacy_gate"],
        [choice["pod"], choice["ae"]],
        ["POD shock profile", "Autoencoder shock profile"],
    ):
        ax.set(
            xlim=(-30, 30),
            ylim=(0.078, 0.30),
            xlabel="Fine cells from exact shock",
            title=title,
        )
        lines = []
        for key, sty, label in zip(
            ["exact", "full_contact", old, new],
            ["exact", "full", "before", "after"],
            ["Exact", "Full DG¹", "Previous", "Revised"],
        ):
            c, ls = styles[sty]
            lines.append((ax.plot([], [], c=c, ls=ls, lw=1.6, label=label)[0], key))
        panels.append(lines)
    handles, labels = shock_axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        title="Shock profiles",
        ncols=2,
        fontsize=8,
        title_fontsize=9,
        loc="center right",
        bbox_to_anchor=(0.977, 0.914),
        frameon=False,
    )
    contact_lines = [
        (contact.plot([], [], color=c, ls=s, lw=1.5, label=label)[0], key)
        for key, c, s, label in [
            ("exact", INK, ":", "Exact"),
            (choice["pod"], RED, "--", "POD"),
            (choice["ae"], TEAL, "-", "Autoencoder"),
        ]
    ]
    contact.legend(frameon=False, fontsize=7)
    names = ["Full DG¹", "Former POD", "Revised POD", "Former AE", "Revised AE"]
    keys = ["full_contact", "legacy_pod", choice["pod"], "legacy_gate", choice["ae"]]
    fig.text(
        0.055,
        0.016,
        "¹ Full DG uses the same contact-corrected flux as the revised elements.",
        fontsize=8,
        color=INK,
    )
    for ax, values, title, unit in [
        (
            fig.add_subplot(gs[1, 1]),
            [1000 * info["methods"][k]["median_seconds"] for k in keys],
            "Online runtime",
            "ms",
        ),
        (
            fig.add_subplot(gs[1, 2]),
            [100 * info["methods"][k]["final_relative_L1_exact"][0] for k in keys],
            "Final density error vs. exact",
            "%",
        ),
    ]:
        y = np.arange(len(keys))
        bars = ax.barh(y, values, color=[INK, RED, TEAL, RED, TEAL])
        ax.set(
            yticks=y,
            yticklabels=names,
            xlim=(0, max(values) * 1.26),
            xlabel=unit,
            title=title,
        )
        ax.invert_yaxis()
        ax.bar_label(bars, fmt="%.2f" if unit == "%" else "%.0f", padding=3, fontsize=8)
    for ax in fig.axes:
        ax.title.set_fontsize(11)
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    _, _, (_, _, c_speed, s_speed) = sod_waves()
    images = []
    # Once contact and shock separate, each moving window contains just one wave.
    for i in np.flatnonzero(t >= 0.05):
        clock.set_text(
            f"t = {t[i]:.3f}     ·     4,096 fine cells     ·     720 reduced steps     ·     2,160 full DG steps"
        )
        for line, key in zip(full.lines, ["exact", choice["ae"]]):
            line.set_data(x, rho[key][i])
        for speed, lines, radius in [
            (c_speed, contact_lines, 74),
            *((s_speed, p, 34) for p in panels),
        ]:
            dist = (x - 0.5 - speed * t[i]) * len(x)
            use = abs(dist) < radius
            for line, key in lines:
                line.set_data(dist[use], rho[key][i, use])
        fig.canvas.draw()
        images.append(
            Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        )
    out = ROOT / "results"
    images[-1].save(out / "element-comparison.png")
    images[0].save(
        out / "element-comparison.gif",
        save_all=True,
        append_images=images[1:],
        duration=[120] * (len(images) - 1) + [900],
        loop=0,
        disposal=1,
        optimize=False,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
