"""Rebuild the visual walkthrough from the small display archive or a fresh run."""

import argparse
from functools import lru_cache
from itertools import product
from pathlib import Path
import json
import subprocess
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb
import numpy as np
from render import raster

INK = "#102b40"
SUB = "#405c70"
LINE = "#cbdbe4"
GREEN = "#007a70"
AMBER = "#c04a18"
SKY = "#9abdd9"
WELD = "#22ab9d"
SLATE = "#6886a6"
GOLD = "#efa540"
HEIGHT = 1.14
# Bottom to top. X filaments run along the section, Y filaments cross it.
LAYER_COLORS = np.array(
    ["#194577", "#ef902f", "#2388ae", "#bd4326", "#86d3e6", "#ffcf69"]
)


def section_layers(x, q):
    # The two coordinates in a y=0 section are (x, z). Track material
    # identity from the undeformed mesh even when neighboring plies buckle.
    ply = np.floor(x[q, 1].mean(axis=1) / (HEIGHT / 6)).astype(int)
    if not np.array_equal(np.unique(ply), np.arange(6)):
        raise ValueError("The center section must intersect all six layers")
    return ply


def rgb(color):
    return np.array(to_rgb(color)) * 255


def label(ax, x, y, msg, size=16, color=INK, bold=False, anchor="left"):
    ax.text(
        x,
        y,
        msg,
        ha=anchor,
        va="center",
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
        zorder=8,
    )


def line(ax, x, y, x1, y1, color=LINE, width=1):
    ax.plot([x, x1], [y, y1], c=color, lw=width, zorder=3)


def page(index, kicker, title, right):
    fig = plt.figure(figsize=(16, 9), dpi=100, facecolor="white")
    a = fig.add_axes([0, 0, 1, 1], xlim=(0, 1600), ylim=(900, 0))
    a.set_axis_off()
    label(a, 58, 48, f"0{index}   /   {kicker.upper()}", 14, GREEN, True)
    label(a, 1542, 48, right, 15, SUB, False, "right")
    label(a, 55, 107, title, 29, INK, True)
    line(a, 58, 155, 1542, 155)
    line(a, 58, 821, 1542, 821)
    return fig, a


def draw(a, x, q, colors, center, view, scale, show_edges=False):
    # Orthographic rendering with a z-buffer and a common physical scale.
    view = np.array(view, dtype=float)
    view /= np.linalg.norm(view)
    right = np.cross([0, 0, 1], view)
    right /= np.linalg.norm(right)
    up = np.cross(view, right)
    xy = x @ np.column_stack((right, -up))
    xy = (xy - (xy.min(0) + xy.max(0)) / 2) * scale
    w, h = (np.ceil(np.ptp(xy, axis=0)).astype(int) + 8).tolist()
    corners = x[q]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 3] - corners[:, 0])
    normal /= np.maximum(1.0e-12, np.linalg.norm(normal, axis=1)[:, None])
    normal *= np.where(normal @ view >= 0, 1, -1)[:, None]
    light = (
        0.57
        + 0.32 * np.maximum(0, normal @ (-0.46 * right + 0.78 * up + 0.43 * view))
        + 0.11 * (normal @ view)
    )
    im = raster(
        (xy + [w / 2, h / 2]) * 2,
        x @ view,
        q,
        colors * light[:, None],
        2 * w,
        2 * h,
        show_edges,
    )
    u, v = center
    a.imshow(
        im,
        extent=(u - w / 2, u + w / 2, v + h / 2, v - h / 2),
        aspect="auto",
        interpolation="lanczos",
    )


class Views:
    def __init__(self, folder):
        self.d = json.loads((folder / "summary.json").read_text())
        with np.load(folder / "views.npz") as f:
            self.data = dict(f)

    @lru_cache(maxsize=4)
    def mesh(self, n):
        t = f"body{n}"
        m = len(self.data[t + "_x"])
        q = np.vstack([self.data[t + "_q"] + j * m for j in range(4)])
        colors = np.array([rgb(SKY), rgb(WELD)])[self.data[t + "_weld"].astype(int)]
        return q, np.tile(colors, (4, 1))

    def body(self, a, n, j, center, scale):
        t = f"body{n}"
        pts = self.data[t + "_x"] + self.data[t][j] / 40000
        x = np.vstack([pts * [i, k, 1] for i, k in product((-1, 1), repeat=2)])
        q, c = self.mesh(n)
        draw(a, x, q, c, center, [0.47, -1, 0.425], scale)

    def section(self, a, n, j, center, scale, s, *, fem=False):
        # The x=0 plane falls between layer 4 filaments. Use y=0 for
        # training, testing and the final comparison at every load.
        t = f"section{n}_1"
        x = self.data[t + "_x"]
        q = self.data[t + "_q"]
        p = x + self.data[t + ("_fem" if fem else "")][j] / 40000
        ply = section_layers(x, q)
        mid = np.array(center) + [0, scale * HEIGHT * (1 - s) / 2]
        for sign in [-1, 1]:
            polys = p[q] * [sign * scale, -scale] + mid
            a.add_collection(
                PolyCollection(
                    polys, facecolors=LAYER_COLORS[ply], edgecolors=INK, linewidth=0.07
                )
            )
        half = (2.6 if n == 8 else 2.02) * scale
        for y in [mid[1], mid[1] - scale * HEIGHT * (1 - s)]:
            line(a, center[0] - half, y, center[0] + half, y, INK, 3.2)

    def training(self, j):
        s = self.d["training"][j]
        fig, a = page(
            1,
            "Offline training",
            "Compress three small woodpiles with full FEM",
            f"{100 * s:g}% compression",
        )
        # Full widths are n times the pitch. All three views share one length scale.
        for n, c in [(2, 220), (4, 668), (6, 1243)]:
            label(a, c, 207, f"{n} × {n}", 21, INK, True, "center")
            self.body(a, n, j, (c, 383), 106)
            label(a, c, 556, f"{n * 0.54:.2f} mm initially", 15, SUB, False, "center")
        line(a, 58, 598, 1542, 598)
        label(a, 58, 660, "6 × 6 center section", 19, INK, True)
        label(a, 58, 708, "Six alternating layers", 16, SUB)
        label(a, 58, 749, "Blue along X   /   Warm colors along Y", 14, SUB)
        self.section(a, 6, j, (1020, 705), 160, s)
        label(
            a,
            58,
            859,
            "Save 3D nodal displacements at each equilibrium. The 8 × 8 specimen stays out of training.",
            16,
            SUB,
        )
        return fig

    def modes(self):
        fig, a = page(
            2,
            "Local reduction",
            "Learn separate 3D bases for welds and straight spans",
            "Two of the trained templates",
        )
        for x, t in [
            (480, "Local mesh"),
            (774, "POD mode 1"),
            (1067, "POD mode 2"),
            (1370, "Quadrature"),
        ]:
            label(a, x, 210, t, 17, SUB, True, "center")
        for row, (key, name) in enumerate(
            [("weld", "Weld"), ("straight", "Straight span")]
        ):
            meta = self.d["components"][key]
            y = 364 + row * 266
            label(a, 58, y - 76, name, 20, INK, True)
            label(a, 58, y - 29, f"{meta['local_dofs']:,} local DOFs", 16, SUB)
            label(a, 58, y + 11, f"{meta['snapshots']} snapshots", 16, SUB)
            label(a, 58, y + 55, f"{meta['rank']} POD modes", 17, GREEN, True)
            pts = self.data[key + "_nodes"]
            q = self.data[key + "_faces"]
            v = self.data[key + "_modes"]
            count = self.data[key + "_samples"]
            for j, c in enumerate((480, 774, 1067, 1370)):
                if j == 0:
                    color = np.tile(rgb(WELD if row == 0 else SKY), (len(q), 1))
                elif j == 3:
                    color = np.array([rgb(GOLD), rgb(SLATE)])[(count == 8).astype(int)]
                else:
                    val = np.linalg.norm(v[j - 1], axis=1)[q].mean(axis=1)
                    color = plt.get_cmap("viridis")(val / val.max())[:, :3] * 255
                draw(
                    a,
                    pts,
                    q,
                    color,
                    (c, y),
                    [0.65, -1, 0.54],
                    365 if row == 0 else 510,
                    j == 0,
                )
        line(a, 58, 495, 1542, 495)
        label(a, 58, 785, "Mode magnitude", 14, SUB, True)
        label(a, 266, 785, "Low", 13, SUB)
        a.imshow(
            np.linspace(0, 1, 256)[None, :],
            extent=(320, 572, 794, 776),
            cmap="viridis",
            aspect="auto",
        )
        label(a, 589, 785, "High", 13, SUB)
        for c, col, txt in [
            (840, GOLD, "4 points per brick"),
            (1194, SLATE, "8 points per brick"),
        ]:
            a.scatter(c, 785, c=col, s=165, marker="s")
            label(a, c + 23, 785, txt, 15, SUB)
        label(
            a,
            58,
            859,
            "Each mode couples x, y and z displacements. The quadrature rule samples material forces and retains full surface contact.",
            15,
            SUB,
        )
        return fig

    def assembly(self):
        d = self.d
        fig, a = page(
            3,
            "Basis transfer",
            "Reuse the same weld modes on a larger domain",
            "Undeformed quarters at one scale",
        )
        for n, c, txt in [(6, 395, "Training"), (8, 1190, "Test")]:
            k = f"body{n}"
            pts = self.data[k + "_x"]
            q = self.data[k + "_q"]
            highlighted = self.data[k + "_selected"]
            colors = np.array([rgb("#c2d6e2"), rgb("#f38a35")])[highlighted.astype(int)]
            label(a, c, 210, f"{txt}   /   {n} × {n}", 20, INK, True, "center")
            draw(a, pts, q, colors, (c, 461), [0.45, 1, -1.25], 144)
            count = d["components"]["weld"][f"count{n}"]
            label(a, c, 707, f"{count} matching welds", 19, AMBER, True, "center")
        a.annotate(
            "",
            xy=(876, 459),
            xytext=(706, 459),
            arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=3, mutation_scale=22),
        )
        label(
            a,
            800,
            776,
            "Each highlighted weld has its own coefficients. Shared face modes couple adjacent components.",
            17,
            INK,
            False,
            "center",
        )
        label(
            a,
            58,
            859,
            f"The test quarter contains {d['counts']['weld']} welds, {d['counts']['straight']} straight spans and {d['counts']['face']} shared faces across {d['types']} templates.",
            16,
            SUB,
        )
        return fig

    def test(self, j):
        j %= len(self.d["levels"])
        d = self.d
        s = d["levels"][j]
        r = d["samples"][j]
        fig, a = page(
            4,
            "8 × 8 test",
            "Assemble the learned components and solve for contact",
            f"{100 * s:g}% compression",
        )
        self.body(a, 8, j, (416, 373), 91)
        for c, col, txt in [
            (82, WELD, "Welds"),
            (330, SKY, "Straight spans"),
        ]:
            a.scatter(c, 203, c=col, s=162, marker="s")
            label(a, c + 20, 203, txt, 15, INK)
        label(
            a,
            415,
            544,
            (
                "DD-FEM   /   Adaptive updates"
                if s > d["correction_at"]
                else "DD-FEM   /   Initial basis"
            ),
            16,
            GREEN,
            True,
            "center",
        )
        label(a, 1140, 203, "Platen reaction (N)", 17, INK, True, "center")
        self.graph(fig, j, [0.55, 0.444, 0.39, 0.29])
        line(a, 58, 586, 1542, 586)
        for c, fem in [(416, True), (1184, False)]:
            z = r["fem_N" if fem else "ddfem_N"]
            label(
                a,
                c,
                627,
                f"{'Full FEM' if fem else 'DD-FEM'}    {z:,.1f} N",
                18,
                INK if fem else GREEN,
                True,
                "center",
            )
            self.section(a, 8, j, (c, 730), 124, s, fem=fem)
        label(
            a,
            58,
            859,
            f"Center sections at y = 0 mm     /     True scale     /     {d['coordinates'][j]:,} DD-FEM coordinates     /     315,562 full FEM coordinates",
            15,
            SUB,
        )
        return fig

    def graph(self, fig, j, box):
        a = fig.add_axes(box)
        a.spines[["top", "right", "left"]].set_visible(False)
        a.spines["bottom"].set_color(LINE)
        a.tick_params(colors=SUB, length=0, pad=6, labelsize=12)
        a.set_axisbelow(True)
        a.grid(axis="y", color=LINE, lw=0.7)
        a.set_xlim(-0.8, 51)
        a.set_ylim(
            0, 1.08 * max(max(r["fem_N"], r["ddfem_N"]) for r in self.d["samples"])
        )
        a.set_xlabel("Compression (%)", fontsize=13, color=SUB, labelpad=8)
        for k, title, color, marker, style in [
            ("fem_N", "Full FEM", INK, "o", "-"),
            ("ddfem_N", "DD-FEM", GREEN, "s", "--"),
        ]:
            a.plot(
                np.array(self.d["levels"][: j + 1]) * 100,
                [t[k] for t in self.d["samples"][: j + 1]],
                lw=2.2,
                color=color,
                ls=style,
                marker=marker,
                mfc="white" if style == "--" else INK,
                markersize=5.5,
                label=title,
            )
        a.legend(loc="upper left", frameon=False, fontsize=12, labelcolor=INK)

    def layers(self):
        """Compare the same material section at one physical scale."""
        fig, a = page(
            5,
            "8 × 8 cross-sections",
            "Track all six layers through compression",
            "Center section at y = 0 mm   /   True scale",
        )
        x, scale = 975, 207
        label(a, 58, 287, "Before loading", 20, INK, True)
        label(a, 58, 334, "0% compression", 16, SUB)
        for i, color in enumerate(LAYER_COLORS):
            cx = 344
            cy = 310 + (2.5 - i) * scale * HEIGHT / 6
            a.scatter(cx, cy, marker="s", s=196, color=color)
            label(a, cx + 20, cy, f"Layer {i + 1}  ·  {'XY'[i % 2]}", 15, INK, True)
        self.section(a, 8, 0, (x, 310), scale, 0.0, fem=True)
        for y, fem in [(549, True), (725, False)]:
            line(a, 58, y - 88, 1542, y - 88)
            label(
                a,
                58,
                y - 23,
                "Full FEM" if fem else "DD-FEM",
                20,
                INK if fem else GREEN,
                True,
            )
            label(a, 58, y + 24, "50% compression", 16, SUB)
            self.section(a, 8, -1, (x, y), scale, 0.50, fem=fem)
        label(
            a,
            58,
            859,
            "Layers are numbered from bottom to top before loading. The red cross-sections belong to the staggered fourth layer.",
            16,
            SUB,
        )
        return fig

    def summary(self):
        d = self.d
        r = d["samples"][-1]
        m = d["measurements"]
        fig, a = page(
            6,
            "8 × 8 results",
            "Compare the load response through 50% compression",
            "Center section at y = 0 mm   /   True scale",
        )
        for x, val, name in [
            (278, f"{m['speedup']:.2f}×", "Online speed-up"),
            (800, f"{100 * m['curve_error']:.2f}%", "Relative load-curve error"),
            (1322, f"{100 * m['final_field_error']:.2f}%", "Final displacement error"),
        ]:
            label(a, x, 227, val, 31, GREEN, True, "center")
            label(a, x, 282, name, 16, SUB, False, "center")
        line(a, 58, 333, 1542, 333)
        for c, fem in [(416, True), (1184, False)]:
            key = "fem" if fem else "ddfem"
            onset = d["fem_onset"] if fem else m["onset"]
            label(
                a,
                c,
                384,
                "Full FEM" if fem else "DD-FEM",
                20,
                INK if fem else GREEN,
                True,
                "center",
            )
            self.section(a, 8, -1, (c, 481), 133, 0.5, fem=fem)
            label(
                a,
                c,
                588,
                f"{r[key + '_s']:,.1f} s     /     {r[key + '_N']:,.2f} N",
                19,
                INK,
                True,
                "center",
            )
            label(
                a,
                c,
                642,
                f"First contact at {onset[0] * 100:.3f}–{onset[1] * 100:.3f}%",
                16,
                SUB,
                False,
                "center",
            )
        label(
            a,
            800,
            721,
            "Both models first detect contact between layers 3 and 5.",
            18,
            INK,
            True,
            "center",
        )
        label(a, 222, 779, "Layers from bottom to top", 15, SUB)
        for i, color in enumerate(LAYER_COLORS):
            x = 565 + i * 147
            a.scatter(x, 779, marker="s", s=200, color=color)
            label(a, x + 22, 779, f"{i + 1}  ·  {'XY'[i % 2]}", 15, INK, True)
        label(
            a,
            58,
            859,
            "Online time includes the adaptive updates. It excludes training, setup, verification and the separate contact-onset searches.",
            15,
            SUB,
        )
        return fig


def movie(v, out):
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        i = 0

        def frame(fig, repeat=1):
            nonlocal i
            path = tmp / f"{i:03d}.png"
            fig.savefig(path)
            plt.close(fig)
            for _ in range(repeat - 1):
                i += 1
                (tmp / f"{i:03d}.png").hardlink_to(path)
            i += 1

        for k, s in enumerate(v.d["training"]):
            frame(v.training(k), 5 if s in (0, 0.5) else 1)
        frame(v.modes(), 18)
        frame(v.assembly(), 16)
        for k, s in enumerate(v.d["levels"]):
            frame(v.test(k), 5 if s in (0, 0.275, 0.5) else 2)
        frame(v.layers(), 16)
        frame(v.summary(), 20)
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-framerate",
            "4",
            "-i",
            str(tmp / "%03d.png"),
        ]
        subprocess.run(
            cmd
            + [
                "-c:v",
                "libx264",
                "-threads",
                "4",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-r",
                "24",
                "-movflags",
                "+faststart",
                str(out / "woodpile.mp4"),
            ],
            check=True,
        )
        subprocess.run(
            cmd
            + [
                "-filter_complex",
                "scale=896:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=192[p];[b][p]paletteuse=dither=none",
                "-loop",
                "0",
                str(out / "woodpile.gif"),
            ],
            check=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("results"))
    p.add_argument(
        "--case", type=Path, help="Export a new display archive from a verified solve"
    )
    p.add_argument("--stills-only", action="store_true")
    args = p.parse_args()
    out = args.output
    if args.case:
        from export_views import export

        export(args.case, out)
    v = Views(out)
    for name, fig in [
        ("training", v.training(v.d["training"].index(0.325))),
        ("components", v.modes()),
        ("assembly", v.assembly()),
        ("transfer", v.test(v.d["levels"].index(0.325))),
        ("layers", v.layers()),
        ("results", v.summary()),
    ]:
        fig.savefig(out / (name + ".png"), dpi=120)
        plt.close(fig)
    if not args.stills_only:
        movie(v, out)


if __name__ == "__main__":
    main()
