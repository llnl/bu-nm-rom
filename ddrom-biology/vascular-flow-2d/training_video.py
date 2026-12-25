"""Replay representative trajectories from the same generator used for POD training."""

import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D as plt_line
from matplotlib.tri import Triangulation
from PIL import Image

from benchmark import CONFIG, DT, NU, N
from reduced import training_runs
from vessels import rotation

INK, DIM, TEAL, GOLD = "#112f43", "#456074", "#00776e", "#e37326"
SPEED = LinearSegmentedColormap.from_list(
    "speed", ["#1e2a60", "#25599b", "#009eac", "#76d4aa", "#f9d04d", "#de5527"]
)
OUTPUT = Path("runs/training")


def select_runs():
    chosen = {}
    for kind in ("tube", "bend", "fork"):
        cases = list(training_runs(kind, N, DT, NU))
        isolated = [case for case in cases if not case.core]
        # One seeded example per shape. The bend and fork also have extended runs.
        index = {"tube": 2, "bend": 1, "fork": 2}[kind]
        chosen[kind] = (
            isolated[index],
            index + 1,
            len(isolated),
            sum(len(c.steps) for c in cases),
        )
        if kind != "tube":
            chosen[kind + "_long"] = cases[4]
    return chosen


class Panel:
    def __init__(self, heading, sub, run):
        self.fig = Figure(figsize=(16, 9), dpi=100, facecolor="white")
        FigureCanvasAgg(self.fig)
        self.times = DT * run.steps
        self.updates = []
        self.text(0.035, 0.922, heading, 25, INK, True)
        self.text(0.036, 0.872, sub, 13.5, DIM)
        timer = self.text(0.964, 0.925, "", 16, TEAL, True, "right")
        stamp = self.text(0.964, 0.876, "", 12, DIM, False, "right")
        self.updates.extend(
            [
                lambda i: timer.set_text(f"Time   {self.times[i]:.2f}"),
                lambda i: stamp.set_text(f"Snapshot   {i + 1:02d} / {len(self.times)}"),
            ]
        )
        self.fig.add_artist(
            plt_line([0.036, 0.964], [0.84, 0.84], color="#d2dfe5", lw=1)
        )
        self.fig.add_artist(
            plt_line([0.036, 0.964], [0.132, 0.132], color="#d2dfe5", lw=1)
        )

    def text(self, x, y, s, size=12, c=INK, bold=False, ha="left"):
        return self.fig.text(
            x, y, s, fontsize=size, color=c, weight="bold" if bold else "normal", ha=ha
        )

    def axis(self, box):
        ax = self.fig.add_axes(box)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.margins(0.055)
        return ax

    def field(self, ax, run, j, arrows=True, mark=False):
        g = run.grids[j]
        _, origin, turn = run.layout[j]
        R = rotation(turn)
        xy = g.xy @ R.T + origin
        data = run.component(j).reshape(len(self.times), -1, 2)
        v = data[:, g.edges].mean(axis=2) @ R.T
        speed = np.linalg.norm(v, axis=2)
        assert speed.max() <= 0.45
        artist = ax.tripcolor(
            Triangulation(*xy.T, g.tri),
            facecolors=speed[0],
            cmap=SPEED,
            vmin=0,
            vmax=0.45,
        )
        self.updates.append(lambda i: artist.set_array(speed[i]))
        if arrows:
            # Sample triangle centroids, keeping a regular spacing in the reference mesh.
            nx = len(np.unique(g.xy[:, 0]))
            cells = g.tri[: len(g.tri) // 2, 0]
            stride = 4 if len(g.ports) == 2 else 5
            ids = np.where(
                ((cells % nx) % stride == stride // 2)
                & ((cells // nx) % stride == stride // 2)
            )[0]
            centers = xy[g.tri[ids]].mean(axis=1)
            uv = v[:, ids]
            lengths = np.linalg.norm(uv, axis=2)
            uv = uv / np.maximum(lengths[:, :, None], 0.025)
            arrows = ax.quiver(
                *centers.T,
                *uv[0].T,
                color="white",
                edgecolor="#193949",
                linewidth=0.48,
                scale_units="xy",
                angles="xy",
                scale=6.5,
                pivot="mid",
                width=0.0075,
                headwidth=3.8,
                headlength=4.4,
                minlength=0,
            )
            self.updates.append(lambda i: arrows.set_UVC(*uv[i].T))
        if mark:
            for port in g.ports:
                coords = g.mid[port] @ R.T + origin
                half = (coords[1] - coords[0]) * 0.5
                a, b = coords[0] - half, coords[-1] + half
                ax.plot(*np.stack([a, b]).T, color="white", lw=4, zorder=5)
                ax.plot(*np.stack([a, b]).T, color=GOLD, lw=2.3, zorder=6)
        return artist

    def key(self, artist, description):
        self.text(0.036, 0.064, "Speed", 12, INK, True)
        cb = self.fig.colorbar(
            artist,
            cax=self.fig.add_axes([0.094, 0.068, 0.265, 0.015]),
            orientation="horizontal",
            ticks=[0, 0.15, 0.30, 0.45],
        )
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=2, labelsize=10, labelcolor=DIM)
        self.text(0.964, 0.062, description, 12.2, DIM, False, "right")

    def draw(self, i):
        for update in self.updates:
            update(i)
        self.fig.canvas.draw()
        return Image.fromarray(
            np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3].copy()
        )


def isolated(cases):
    panel = Panel(
        "Local training simulations for 2D blood flow",
        "One full FEM run per shape   /   Independent boundary loads   /   Arrows show flow direction",
        cases["tube"][0],
    )
    for j, (kind, name) in enumerate(
        [
            ("tube", "Straight vessel"),
            ("bend", "Curved vessel"),
            ("fork", "Bifurcation"),
        ]
    ):
        case, idx, count, total = cases[kind]
        x = 0.036 + j * 0.316
        cx = x + 0.148
        panel.text(cx, 0.776, name, 17, INK, True, "center")
        panel.text(
            cx, 0.738, f"Isolated run {idx} of {count}", 12, DIM, False, "center"
        )
        ax = panel.axis([x, 0.404, 0.296, 0.314])
        art = panel.field(ax, case, 0)
        g = case.grids[0]
        flow = (
            case.fields.reshape(len(case.steps), -1, 2)[:, g.ports[0], 0].mean(axis=1)
            * g.width
        )
        panel.text(x + 0.012, 0.366, "Inlet flow rate", 12, INK, True)
        current = panel.text(x + 0.276, 0.366, "", 12, TEAL, True, "right")
        ax = panel.fig.add_axes([x + 0.04, 0.222, 0.235, 0.115])
        ax.plot(panel.times, flow, color=TEAL, lw=2.4)
        ax.set(
            xlim=(0, 2),
            ylim=(0, 0.24),
            xticks=[0, 0.5, 1, 1.5, 2],
            yticks=[0, 0.1, 0.2],
        )
        ax.tick_params(labelsize=10, labelcolor=DIM, color="#b5c8d1", length=3)
        ax.spines[["top", "right"]].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set_color("#b5c8d1")
        ax.grid(axis="y", alpha=0.25)
        cursor = ax.axvline(0, color=INK, alpha=0.5, lw=1.1)
        dot = ax.scatter(
            [], [], s=90, facecolor=GOLD, edgecolor="white", zorder=4, clip_on=False
        )

        def trace(i, f=flow, point=dot, bar=cursor, label=current):
            point.set_offsets([[panel.times[i], f[i]]])
            bar.set_xdata([panel.times[i]] * 2)
            label.set_text(f"{f[i]:.3f}")

        panel.updates.append(trace)
        panel.text(
            cx,
            0.153,
            f"All runs    {total} snapshots  →  {CONFIG[kind][0]} POD modes",
            11.7,
            INK,
            True,
            "center",
        )
    panel.key(
        art,
        "Dimensionless time on the horizontal axes   /   All velocity fields use the same scale",
    )
    return panel


def extended(cases):
    bend, fork = cases["bend_long"], cases["fork_long"]
    panel = Panel(
        "Developing the flow before the junction",
        "Straight extensions let the velocity profile develop. Only the central component enters the training set.",
        bend,
    )
    panel.text(0.254, 0.771, "Full local domain", 16, INK, True, "center")
    panel.text(0.728, 0.771, "Region retained for POD", 16, TEAL, True, "center")
    panel.text(
        0.254,
        0.73,
        "Orange lines mark the component boundaries",
        11.7,
        DIM,
        False,
        "center",
    )
    panel.text(
        0.728,
        0.73,
        "Same solution, enlarged to show the velocity field",
        11.7,
        DIM,
        False,
        "center",
    )
    for j, (case, name) in enumerate([(bend, "Bend"), (fork, "Fork")]):
        ax = panel.axis(
            [0.047, 0.532, 0.411, 0.165] if not j else [0.055, 0.154, 0.397, 0.356]
        )
        # Rotate the whole fork diagram so the two long outlets fit on one row.
        if j:
            layout = case.layout
            case = replace(
                case,
                layout=[
                    (kind, np.asarray(origin) @ rotation(-1).T, turn - 1)
                    for kind, origin, turn in layout
                ],
            )
        for k in range(len(case.grids)):
            if k != case.core:
                panel.field(ax, case, k, False)
        art = panel.field(ax, case, case.core, False, True)
        panel.text(0.487, 0.60 if not j else 0.322, "→", 26, GOLD, True, "center")
        zoom = panel.axis(
            [0.57, 0.50, 0.316, 0.21] if not j else [0.57, 0.15, 0.316, 0.315]
        )
        panel.field(zoom, case, case.core, True, True)
        panel.text(0.937, 0.608 if not j else 0.319, name, 13, INK, True, "right")
    panel.key(
        art,
        "5 extended runs per shape   ×   40 saved states   =   200 extra snapshots per shape",
    )
    return panel


def main():
    dest = OUTPUT / "frames"
    dest.mkdir(parents=True, exist_ok=True)
    cases = select_runs()
    index = 0
    for name, build in [("isolated", isolated), ("extended", extended)]:
        panel = build(cases)
        images = []
        for i in range(len(panel.times)):
            frame = panel.draw(i)
            frame.save(dest / f"{index:03d}.png")
            index += 1
            images.append(
                frame.resize((1120, 630), Image.Resampling.LANCZOS).quantize(
                    240, dither=Image.Dither.NONE
                )
            )
        frame.save(OUTPUT / f"{name}.png")
        images[0].save(
            OUTPUT / f"{name}.gif",
            save_all=True,
            append_images=images[1:],
            duration=[200] * (len(images) - 1) + [1400],
            loop=0,
        )
        for _ in range(6):
            frame.save(dest / f"{index:03d}.png")
            index += 1
    if shutil.which("ffmpeg"):
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                "5",
                "-i",
                str(dest / "%03d.png"),
                "-frames:v",
                str(index),
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-movflags",
                "+faststart",
                str(OUTPUT / "training.mp4"),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
