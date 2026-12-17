"""Orthographic tube with a projected reference line and matched response curves."""

import json
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from matplotlib.font_manager import FontProperties, findfont
from PIL import Image, ImageDraw, ImageFont

from branch import DS
from contact import D

from run import TURNS as turns
from multi import pairs, STIFF, RADIUS

adaptive = "--adaptive" in sys.argv
stem = "adaptive" if adaptive else "multicontact"
stats = json.loads(
    Path("rank_metrics.json" if adaptive else "metrics.json").read_text()
)
data = {k: np.load(k + ".npz")["x"] for k in ("full", "sampled")}
if adaptive:
    data["sampled"] = np.load("adaptive.npz")["x"]
    timings = json.loads(Path("rank_times.json").read_text())
    standard_speedup = np.median(timings["full"]) / np.median(timings["prior"])
    compiled_speedup = np.median(timings["full"]) / np.median(timings["adaptive"])
ink = "#122f49"
teal = "#00766b"
blue = "#205592"
rust = "#ba4c21"
muted = "#49637c"
paper = "#f7fafb"
S = 2


@lru_cache(None)
def font(n, b):
    return ImageFont.truetype(
        findfont(
            FontProperties(family="DejaVu Sans", weight="bold" if b else "normal")
        ),
        n * S,
    )


def frame(k):
    im = Image.new("RGB", (1500 * S, 936 * S), paper)
    d = ImageDraw.Draw(im)

    def text(x, y, s, n=19, c=ink, b=False, anc="lm"):
        d.text((x * S, y * S), s, fill=c, font=font(n, b), anchor=anc)

    def rect(x, y, u, v, c):
        d.rectangle((x * S, y * S, u * S, v * S), fill=c)

    def dot(x, y, r, c):
        d.ellipse(((x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S), fill=c)

    def line(xy, c, w=2):
        d.line(
            [tuple(z) for z in np.rint(np.array(xy) * S).astype(int)],
            fill=c,
            width=int(w * S),
            joint="curve",
        )

    turn = turns[k]
    row = stats["sampled"]["steps"][k]
    x = data["sampled"][k]
    ref = data["full"][k]
    count = len(row["zones"])
    rect(0, 0, 1500, 8, teal)
    text(
        45,
        55,
        (
            "Adaptive DD-FEM for a twisting rod"
            if adaptive
            else "How a twisted rod forms a supercoil"
        ),
        37,
        ink,
        True,
    )
    text(
        45,
        103,
        (
            f"64 patches    /    {row['low_patches']} use 6 modes    /    {64-row['low_patches']} use 12 modes"
            if adaptive
            else "DNA-inspired mechanics    /    64 patches    /    12 frozen POD modes per patch"
        ),
        21,
        muted,
    )
    text(1450, 54, f"{turn:.2f} turns", 32, ink, True, "rm")
    text(
        1450,
        103,
        (
            "Two contact regions"
            if count == 2
            else "Extended contact band" if turn >= 1.70 else "One contact region"
        ),
        22,
        rust,
        True,
        "rm",
    )
    line([(45, 136), (1455, 136)], "#c8d6df")
    line([(845, 166), (845, 808)], "#c8d6df")
    if adaptive:
        for x0, c, label in ((46, "#6052b3", "6 modes"), (220, teal, "12 modes")):
            rect(x0, 170, x0 + 21, 190, c)
            text(x0 + 32, 180, label, 19, c, True)
        text(420, 180, "White dashes show full FEM", 18, muted)
    else:
        text(46, 180, "DD-FEM", 22, teal, True)
        text(175, 180, "White dashes trace the full FEM centerline", 18, muted)
    scale = min(
        710 / (x[-1, 0] + 0.4), (435 if adaptive else 475) / (np.ptp(x[:, 2]) + 0.4)
    )
    ox = 420 - x[-1, 0] * scale / 2

    def project(z):
        return np.column_stack((ox + z[:, 0] * scale, 300 - z[:, 2] * scale))

    pts = project(x)
    refpts = project(ref)
    for i in np.argsort(x[:-1:8, 1]) * 8:
        a = np.clip(0.55 + 1.6 * x[i, 1], 0, 1)
        col = tuple(
            (np.array([0, 86, 88]) * a + np.array([114, 184, 188]) * (1 - a)).astype(
                int
            )
        )
        if adaptive and min(i, 4095 - i) < row["low_patches"] * 32:
            col = tuple(
                (
                    np.array([72, 54, 164]) * a + np.array([162, 155, 219]) * (1 - a)
                ).astype(int)
            )
        line(pts[i : i + 9], col, scale * D)
        dot(*pts[i], scale * D / 2, col)
    for i in range(0, len(pts) - 1, 55):
        line(refpts[i : i + 27], "white", 2)
    rect(ox - 10, 265, ox + 2, 335, ink)
    end = pts[-1]
    dot(*end, 27, ink)
    dot(*end, 21, "#e0edf0")
    phi = turn * 2 * np.pi
    line([end, end + 19 * np.array([np.cos(phi), -np.sin(phi)])], rust, 4)
    for key in ("full", "sampled"):
        z = data[key][k]
        p = pairs(z)
        f = STIFF * (RADIUS - np.linalg.norm(z[p[:, 1]] - z[p[:, 0]], axis=1)) ** 2
        if key == "sampled":
            for pair, load in zip(p, f):
                dot(*pts[pair].mean(0), 2.7 + 3 * np.sqrt(load), "#ffb020")
        w = np.bincount(p[:, 0], f, minlength=len(z))[::16]
        s = np.arange(len(w)) * DS * 16

        def xp(b):
            return 938 + (b - 1.4) * 490 / 1.8

        def yp(b):
            return 410 - b * 45

        if key == "full":
            text(899, 180, "Normal force per site", 24, ink, True)
            for b in (0, 2, 4):
                line([(938, yp(b)), (1428, yp(b))], "#d7e1e8")
                text(920, yp(b), str(b), 17, muted, False, "rm")
            for b in (1.4, 1.85, 2.3, 2.75, 3.2):
                text(xp(b), 434, f"{b:g}", 16, muted, False, "mm")
            text(1183, 467, "Arc length along the first arm", 18, muted, False, "mm")
            keep = (s >= 1.375) & (s <= 3.21)
            line(np.c_[xp(s[keep]), yp(w[keep])], blue, 3)
        else:
            for b, v in zip(s, w):
                if v > 0:
                    dot(xp(b), yp(v), 4.4, teal)
    text(899, 531, "Axial extension", 24, ink, True)
    text(1440, 531, f"{row['extension']:.3f}", 24, teal, True, "rm")

    def xx(t):
        return 938 + (t - 0.89) * 490 / 1.11

    def yy(b):
        return 742 - (b - 2.5) * 48

    rect(xx(1.44), 571, xx(1.70), 742, "#fce8cd")
    for b in (3, 4, 5, 6):
        line([(938, yy(b)), (1428, yy(b))], "#d7e1e8")
        text(920, yy(b), str(b), 17, muted, False, "rm")
    for t in (0.89, 1.2, 1.44, 1.70, 2.0):
        text(xx(t), 768, f"{t:g}", 16, muted, False, "mm")
    text(1183, 805, "Imposed turns", 18, muted, False, "mm")
    text(xx(1.57), 590, "2 regions", 16, rust, True, "mm")
    line(np.c_[xx(turns), yy(data["full"][:, -1, 0])], "#c2d0d9", 3)
    if k:
        line(np.c_[xx(turns[: k + 1]), yy(data["full"][: k + 1, -1, 0])], blue, 4)
    for i in range(0, k + 1, 4):
        dot(xx(turns[i]), yy(data["sampled"][i, -1, 0]), 4, teal)
    dot(xx(turn), yy(row["extension"]), 7, rust)
    if adaptive:
        # The strip is in material order, independent of the projected tube depth.
        for j in range(64):
            c = "#6052b3" if min(j, 63 - j) < row["low_patches"] // 2 else teal
            rect(49 + 11.8 * j, 736, 59 + 11.8 * j, 751, c)
    dot(53, 793, 7, "#ffb020")
    text(73, 793, "Loaded pair midpoints", 18, muted)
    text(
        805,
        793,
        f"Displacement error   {stats['error'][k]*100:.4f}%",
        19,
        ink,
        True,
        "rm",
    )
    rect(0, 850, 1500, 936, ink)
    if adaptive:
        text(45, 878, f"{standard_speedup:.2f}× with standard Newton", 22, "white", True)
        text(45, 908, f"{compiled_speedup:.2f}× with compiled ROM loop", 17, "white")
    else:
        text(45, 893, f"{stats['speedup']:.2f}× online speedup", 24, "white", True)
    line([(460, 893), (509, 893)], "#88bdf9", 4)
    text(523, 893, "Full FEM", 19, "white")
    dot(686, 893, 6, "#55d8c3")
    text(704, 893, "DD-FEM", 19, "white")
    text(
        1450,
        893,
        f"Total normal force   {row['reaction']:.3f}",
        22,
        "white",
        True,
        "rm",
    )
    return im.resize((1500, 936), Image.Resampling.LANCZOS)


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
            "1500x936",
            "-r",
            "24",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            stem + ".mp4",
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        for i in range(len(turns)):
            im = frame(i)
            if i == 71:
                im.save("adaptive-two-regions.png" if adaptive else "two-regions.png")
            if i == len(turns) - 1:
                im.save(stem + ".png")
            if i % 2 == 0 or i == len(turns) - 1:
                frames.append(im.resize((1000, 624), Image.Resampling.LANCZOS))
            for _ in range(42 if i == len(turns) - 1 else 15 if i in (0, 71) else 4):
                proc.stdin.write(im.tobytes())
    if proc.returncode:
        raise RuntimeError("Video encoding failed")
    frames[0].save(
        stem + ".gif",
        save_all=True,
        append_images=frames[1:],
        duration=[320] * (len(frames) - 1) + [1750],
        loop=0,
        disposal=2,
    )
