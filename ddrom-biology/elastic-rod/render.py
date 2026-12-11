"""Render all 24 equilibria and the rest shape, with no time interpolation."""

import json
import subprocess
from functools import lru_cache

import numpy as np
from matplotlib.font_manager import FontProperties, findfont
from PIL import Image, ImageDraw, ImageFont

from rod import N, centerline, interpolation

data = np.load("rod_fields.npz")
report = json.load(open("benchmark.json"))
rest = centerline(data["rest"])
S = 2
ink = "#15334b"
teal = "#00796c"
blue = "#27589e"
muted = "#496578"
orange = "#bf4f21"
light = "#d6e4e8"


@lru_cache(None)
def font(size, bold):
    return ImageFont.truetype(
        findfont(
            FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
        ),
        size * S,
    )


def frame(step):
    im = Image.new("RGB", (1500 * S, 870 * S), "#f8fafb")
    d = ImageDraw.Draw(im)

    def text(x, y, s, n=20, color=ink, b=False, anchor="lm"):
        d.text((x * S, y * S), s, fill=color, font=font(n, b), anchor=anchor)

    def line(xy, c, w):
        d.line(
            [tuple(v) for v in np.rint(np.array(xy) * S).astype(int)],
            fill=c,
            width=int(w * S),
            joint="curve",
        )

    def dot(xy, r, c):
        x, y = xy
        d.ellipse(((x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S), fill=c)

    def box(x, y, x1, y1, c):
        d.rectangle((x * S, y * S, x1 * S, y1 * S), fill=c)

    box(0, 0, 1500, 8, teal)
    text(42, 56, "From a short rod to a four-turn helix", 38, ink, True)
    text(
        44,
        104,
        "DNA-inspired elastic rod   /   Combined bending and twist   /   24 equilibrium steps",
        21,
        muted,
    )
    text(1454, 54, f"Load   {step/24:.0%}", 26, teal, True, "rm")
    box(1190, 91, 1454, 99, light)
    if step:
        box(1190, 91, 1190 + 264 * step / 24, 99, teal)
    box(35, 145, 468, 736, "#eaf2f4")
    text(60, 180, "Local training", 26, ink, True)
    text(60, 218, "32 load cases on two patches", 20, muted)
    training = rest[: 2 * N + 1]
    chord = training[-1] / np.linalg.norm(training[-1])
    side = np.array([-1.0, 1.0, 0.0]) / np.sqrt(2)
    scale = 338 / np.linalg.norm(training[-1])
    projected = np.column_stack(
        (78 + scale * (training @ chord), 327 + scale * (training @ side))
    )
    for j in range(2):
        v = projected[j * N : (j + 1) * N + 1]
        line(v, [blue, teal][j], 9)
        dot(v[0], 6, ink)
        dot(v[-1], 6, ink)
    text(250, 359, "Two patches in the rest shape", 17, muted, False, "mm")
    text(60, 407, "12 shared POD modes", 22, ink, True)
    A = interpolation(data["basis"])
    for j in range(3):
        X = np.linspace(65 + j * 133, 169 + j * 133, N + 1)
        line([(X[0], 490), (X[-1], 490)], "#a6bfc6", 1)
        mode = A[:, :, 3 + j]
        for z, col in enumerate((blue, teal, orange)):
            line(
                np.column_stack((X, 490 - 44 * mode[:, z] / abs(mode).max())), col, 2.5
            )
        text(X.mean(), 552, f"Mode {j+1}", 16, muted, False, "mm")
    for j, (name, col) in enumerate(
        zip(["Azimuth", "Elevation", "Spin"], [blue, teal, orange])
    ):
        dot((70 + j * 141, 590), 5, col)
        text(82 + j * 141, 590, name, 16, muted)
    text(60, 640, "8 of 64 points per patch", 22, ink, True)
    for i in range(N):
        xy = (68 + i * 5.8, 687)
        dot(xy, 2, "#95b1bb")
    for i in data["ids"]:
        dot((68 + i * 5.8, 687), 6, orange)

    def project(x, ox):
        h = 0.94 * x[:, 0] - 0.342 * x[:, 1]
        depth = 0.342 * x[:, 0] + 0.94 * x[:, 1]
        return (
            np.column_stack(
                (ox + 324 * h, 700 - 324 * (0.976 * x[:, 2] - 0.22 * depth))
            ),
            depth,
        )

    for k, (key, name, col, ox) in enumerate(
        [
            ("full", "Full FEM", blue, 656),
            ("sampled", "Hyper-reduced DD-FEM", teal, 1140),
        ]
    ):
        mid = ox + 68
        text(mid, 175, name, 24, col, True, "mm")
        text(
            mid,
            211,
            f"{report[key]['unknowns']:,} unknowns   /   {report[key]['points']:,} points",
            18,
            muted,
            False,
            "mm",
        )
        pts = rest if not step else data[key][step - 1]
        v, z = project(pts, ox)
        old, _ = project(rest, ox)
        for j in range(0, len(old) - 1, 22):
            line(old[j : j + 12], "#b3c6cd", 3)
        rgb = np.array([int(col[j : j + 2], 16) for j in (1, 3, 5)])
        for j in np.argsort(z[:-1:4]) * 4:
            shade = 0.22 * (1 - np.clip((z[j] + 0.1) / 0.56, 0, 1))
            color = tuple((rgb * (1 - shade) + 255 * shade).astype(int))
            line(v[j : j + 5], color, 11)
            dot(v[j], 5.5, color)
        for pos in v[N:-1:N]:
            dot(pos, 3.3, "white")
        dot(v[-1], 8, orange)
        box(ox - 21, 699, ox + 21, 707, ink)
        for i in range(-2, 3):
            line([(ox + 8 * i, 708), (ox + 8 * i - 5, 716)], ink, 2)
    line([(967, 155), (967, 715)], light, 1)
    text(
        974,
        744,
        "Dashed line = rest shape     •     White dots = patch boundaries",
        17,
        muted,
        False,
        "mm",
    )
    box(0, 772, 1500, 870, ink)
    text(42, 820, f"{report['sampled']['speedup']:.2f}× faster", 28, "white", True)
    text(318, 820, "32 patches   /   16× training length", 22, "#cbe4eb")
    err = (
        "—"
        if step == 0
        else f"{100*report['sampled']['errors']['displacement'][step-1]:.5f}%"
    )
    text(1450, 820, "Relative displacement error   " + err, 23, "white", True, "rm")
    return im.resize((1500, 870), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    frames = [frame(i) for i in range(25)]
    frames[-1].save("rod.png")
    gif = [v.resize((1000, 580), Image.Resampling.LANCZOS) for v in frames]
    gif[0].save(
        "rod.gif",
        save_all=True,
        append_images=gif[1:],
        duration=[850] + [220] * 23 + [2000],
        loop=0,
        disposal=2,
    )
    with subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1500x870",
            "-r",
            "20",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "rod.mp4",
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        for i, img in enumerate(frames):
            for _ in range(18 if i == 0 else 40 if i == 24 else 5):
                proc.stdin.write(img.tobytes())
    if proc.returncode:
        raise RuntimeError("Video encoding failed")
