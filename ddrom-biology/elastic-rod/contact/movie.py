"""Orthographic tube and local contact views for the actual solved load steps."""

import json
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from matplotlib.font_manager import FontProperties, findfont
from PIL import Image, ImageDraw, ImageFont

from contact import closest
from cycle import LOADS, PEAK
from setup_rod import D

data = np.load("cycle.npz")
stats = json.loads(Path("cycle.json").read_text())
dist = json.loads(Path("separations.json").read_text())
X = data["sampled"]
free = data["free"]
ink = "#112f47"
teal = "#00766b"
red = "#bd451f"
gray = "#486476"
blue = "#315892"
bg = "#f6f9fa"
S = 2


@lru_cache(None)
def font(size, bold):
    return ImageFont.truetype(
        findfont(
            FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
        ),
        size * S,
    )


def contact_plane(x):
    i, j = np.mgrid[3770:3910, 4280:4415].reshape(2, -1)
    s, t, v, d = closest(x, i, j)
    h = np.argmin(d)
    a, b = i[h], j[h]
    midpoint = x[a] + s[h] * (x[a + 1] - x[a]) + v[h] * 0.5
    n = v[h] / d[h]
    e = (x[a + 1] - x[a]) + (x[b + 1] - x[b])
    e -= n * (n @ e)
    return midpoint, n, e / np.linalg.norm(e), a, b


def frame(k):
    im = Image.new("RGB", (1500 * S, 930 * S), bg)
    draw = ImageDraw.Draw(im)

    def txt(x, y, text, size=20, color=ink, bold=False, anchor="lm"):
        draw.text(
            (x * S, y * S), text, font=font(size, bold), fill=color, anchor=anchor
        )

    def line(xy, col, w=2):
        draw.line(
            [tuple(z) for z in np.rint(np.array(xy) * S).astype(int)],
            fill=col,
            width=round(w * S),
            joint="curve",
        )

    def rect(a, b, c, d, color):
        draw.rectangle((a * S, b * S, c * S, d * S), fill=color)

    def dot(x, y, r, color):
        draw.ellipse(((x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S), fill=color)

    def ring(x, y, r, color, w):
        draw.ellipse(
            ((x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S),
            outline=color,
            width=w * S,
        )

    x = X[k]
    load = LOADS[k]
    active = stats["sampled"]["steps"][k]["reaction"] > 1.0e-8
    rect(0, 0, 1500, 8, teal)
    txt(45, 51, "Self-contact in a 16-turn elastic rod", 36, ink, True)
    txt(
        47,
        99,
        "DD-FEM    /    128 patches    /    Same 12 local modes trained on two patches",
        21,
        gray,
    )
    status = ("Loading" if k <= PEAK else "Unloading") + f"   {load:.0%}"
    txt(1455, 48, status, 26, ink, True, "rm")
    txt(
        1455,
        95,
        "In contact" if active else "Separated",
        22,
        red if active else teal,
        True,
        "rm",
    )
    ox = 750 - 124 * x[-1, 2]

    def project(p):
        return np.column_stack((ox + 248 * p[:, 2], 410 - 248 * p[:, 0]))

    pts = project(x)
    # Draw the far side first. Depth shading distinguishes overlapping turns.
    base = np.array([15, 106, 108])
    for i in np.argsort(x[:-1:8, 1]) * 8:
        a = np.clip(x[i, 1] / 0.30, 0, 1)
        col = tuple((base * a + np.array([110, 167, 185]) * (1 - a)).astype(int))
        line(pts[i : i + 9], col, D * 248)
        dot(*pts[i], D * 124, col)
    rect(ox - 6, 385, ox + 3, 435, ink)
    point, n, e, i, j = contact_plane(x)
    px, py = project(point[None, :])[0]
    ring(px, py, 40, red if active else ink, 3)
    dot(px, py, 5, red) if active else None
    txt(54, 488, "Clamped base", 17, gray)
    txt(750, 488, "Closest pair shown in cross section below", 17, gray, False, "mm")
    txt(1448, 488, "Free end", 17, gray, False, "rm")
    line([(42, 511), (1458, 511)], "#c9d9df")
    # Both detail views use identical magnification. Local axes follow the nearest pair.
    mag = min(1770, 368 / (dist["sampled"][k] + D))
    for pos, arr, name, label, color in [
        (245, free[k], "Contact disabled", "free", red),
        (712, x, "Contact enforced", "sampled", teal),
    ]:
        txt(pos, 551, name, 23, ink, True, "mm")
        p, n, e, i, j = contact_plane(arr)
        distance = dist[label][k]
        # Normal section through the two nearest centerline points.
        rad = D * mag / 2
        half = distance * mag / 2
        for side, col in [(-1, blue), (1, teal)]:
            cx = pos + side * half
            dot(cx, 681, rad, col)
            ring(cx, 681, rad - 6, "#a7d3d9", 1)
            dot(cx, 681, 3, "white")
        if distance < D - 1.0e-7:
            ell = np.sqrt(rad * rad - half * half)
            for row in np.arange(-ell, ell, 0.5):
                width = np.sqrt(rad * rad - row * row) - half
                line([(pos - width, 681 + row), (pos + width, 681 + row)], "#ec7848", 1)
        if active and label == "sampled":
            dot(pos, 681, 6, "#ffb74c")
        gap = (distance / D - 1) * 100
        msg = (
            f"{-gap:.1f}% overlap"
            if gap < -1.0e-5
            else "Touching" if abs(gap) < 1.0e-5 else f"Gap  {gap:.1f}% of diameter"
        )
        txt(pos, 804, msg, 20, red if gap < -1.0e-5 else teal, True, "mm")
    txt(975, 551, "Minimum separation / diameter", 21, ink, True)
    x0, x1 = 1011, 1451

    def Y(v):
        return 755 - (v - 1) * 56

    xx = np.linspace(x0, x1, len(LOADS))
    for v in (1, 2, 3):
        line([(x0, Y(v)), (x1, Y(v))], "#b4c9ce" if v != 1 else ink, 1)
        txt(x0 - 12, Y(v), str(v), 16, gray, False, "rm")
    for key, col in [("free", red), ("sampled", teal)]:
        y = Y(np.array(dist[key]) / D)
        line(np.column_stack((xx, y)), "#d3dee3", 2)
        if k:
            line(np.column_stack((xx[: k + 1], y[: k + 1])), col, 4)
        dot(xx[k], y[k], 5, col)
    for xo, col, msg in [(1014, red, "Disabled"), (1220, teal, "Enforced")]:
        line([(xo, 806), (xo + 28, 806)], col, 4)
        txt(xo + 38, 806, msg, 17, gray)
    txt(
        x1,
        582,
        "Load step  " + str(k + 1) + " / " + str(len(LOADS)),
        16,
        gray,
        False,
        "rm",
    )
    rect(0, 845, 1500, 930, ink)
    txt(45, 888, f"{stats['speedup']:.2f}× faster than full FEM", 24, "white", True)
    txt(
        522,
        888,
        f"Peak displacement error   {100*stats['peak_error']:.6f}%",
        21,
        "#e3f5f5",
    )
    txt(
        1450,
        888,
        f"Reaction   {stats['sampled']['steps'][k]['reaction']:.3f}",
        22,
        "white",
        True,
        "rm",
    )
    return im.resize((1500, 930), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    frames = []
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
            "1500x930",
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
            "self-contact.mp4",
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        for k in range(len(X)):
            im = frame(k)
            if k == PEAK:
                im.save("self-contact.png")
            frames.append(im.resize((1000, 620), Image.Resampling.LANCZOS))
            for _ in range(36 if k == PEAK else 12 if k in (0, len(X) - 1) else 5):
                proc.stdin.write(im.tobytes())
    if proc.returncode:
        raise RuntimeError("Video encoding failed")
    frames[0].save(
        "self-contact.gif",
        save_all=True,
        append_images=frames[1:],
        duration=[
            1800 if i == PEAK else 600 if i in (0, len(X) - 1) else 250
            for i in range(len(X))
        ],
        loop=0,
        disposal=2,
    )
