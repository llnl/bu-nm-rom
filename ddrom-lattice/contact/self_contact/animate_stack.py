"""Render the recorded guided stack, with no additional equilibrium solves."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scale_contact import OUT, STEPS
from solid import arch

ROOT = OUT / "1000"
MOVIE = ROOT / "DD-FEM-1000-strut-self-contact.mp4"
W, H, FPS = 1920, 1080, 24
BG = "#f6f8fa"
INK = "#102d42"
MUTED = "#49657a"
TEAL = "#107c89"
ORANGE = "#d64917"
LINE = "#cbd8e0"
S = 2
PAIR = 499


def native(solid=False):
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / "view.so"
        subprocess.run(
            [
                "cc",
                "-O3",
                "-std=c99",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("stack_view.c")),
                "-lm",
                "-o",
                str(so),
            ],
            check=True,
        )
        lib = ct.CDLL(str(so))
        if solid:
            f = lib.surface
            i, p = ct.c_int, ct.c_void_p
            f.argtypes = [i, i, p, p, p, i, p, p, i, p, ct.c_double]
            f.restype = i
            return f
        f = lib.render
        f.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 5 + [ct.c_double]
        f.restype = None
        return f


@lru_cache(None)
def font(size, bold):
    name = "Arial Bold.ttf" if bold else "Arial.ttf"
    path = Path("/System/Library/Fonts/Supplemental") / name
    if not path.exists():
        import matplotlib.font_manager as fm

        path = fm.findfont(
            fm.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
        )
    return ImageFont.truetype(str(path), size * S)


def timeline():
    yield from [(0, 0.0)] * 24
    for i in range(32):
        frames = [13, 13, 13, 13, 5, 5, 15, 13, 13, 13, 13, 13, 13, 13, 13, 13][
            min(i, 31 - i)
        ]
        for k in range(1, frames):
            yield i, k / frames
        yield i + 1, 0.0
        if i + 1 in (7, 25):
            yield from [(i + 1, 0.0)] * 12
        if i + 1 == 16:
            yield from [(16, 0.0)] * 42
    yield from [(32, 0.0)] * 25


class Movie:
    solid = False
    output = MOVIE

    def __init__(self):
        data = np.load(ROOT / "dd.npz")
        self.u = data["local"].reshape(33, 500, 225, 3)
        self.h = np.column_stack((np.zeros((33, 50)), data["h"]))
        self.l = data["load"]
        self.x = arch(2)[0]
        # Adjacent end faces must lie on opposite sides of each 1 mm junction.
        z = self.u.reshape(33, 500, 9, 25, 3)[..., 2]
        np.testing.assert_allclose(z[:, :, :, 0], 0.0, atol=1e-10)
        np.testing.assert_allclose(
            z[:, :-50, :, -1] + self.h[:, :-50, None],
            np.broadcast_to(self.h[:, 50:, None], (33, 450, 9)),
            atol=1e-10,
        )
        self.render = native()
        self.count = (self.l > 1e-8).sum(axis=(1, 2))
        rows = json.loads((ROOT / "dd.json").read_text())["rows"]
        np.testing.assert_array_equal(self.count, [r["active"] for r in rows])
        np.testing.assert_allclose(STEPS, [r["strain"] for r in rows])
        assert self.l.shape == (33, 500, 69) and np.isfinite(self.u).all()
        self.active = (self.l > 1e-8).any(axis=2).sum(axis=1)
        self.sequence = list(timeline())

    def frame(self, i, t, phase):
        def blend(a):
            return a[i] if not t else (1 - t) * a[i] + t * a[i + 1]

        positions = np.ascontiguousarray(self.x + blend(self.u), dtype=np.float64)
        heights = np.ascontiguousarray(blend(self.h), dtype=np.float64)
        assert positions.shape == (500, 225, 3) and heights.shape == (500,)
        # Only show closed contacts during interpolation if both end states agree.
        loads = blend(self.l)
        if t:
            loads = np.where((self.l[i] > 1e-8) & (self.l[i + 1] > 1e-8), loads, 0.0)
        forces = loads.sum(axis=1)
        engaged = forces > 1e-8
        n = int((loads > 1e-8).sum()) if self.solid else int(engaged.sum())
        strain = 100 * blend(STEPS)
        closed = engaged[PAIR]
        accent = ORANGE if closed else TEAL
        section = positions[PAIR].reshape(3, 3, 25, 3)[:, 0 if self.solid else 1, :][
            :, :, [0, 2]
        ]
        original = self.x.reshape(3, 3, 25, 3)[:, 1, :][:, :, [0, 2]]
        cx, cz = section[0, 12]
        gap = max(0, 2 * cx)
        if not t:
            assert n == self.active[i] and (loads > 1e-8).sum() == self.count[i]
            assert (gap < 1e-8) == closed
        im = Image.new("RGB", (W * S, H * S), BG)
        d = ImageDraw.Draw(im)

        def label(x, y, txt, size=25, color=INK, bold=False, anchor="lm"):
            d.text(
                (x * S, y * S), txt, font=font(size, bold), fill=color, anchor=anchor
            )

        def line(points, color=LINE, width=2):
            d.line(
                [(round(x * S), round(y * S)) for x, y in points],
                fill=color,
                width=round(width * S),
                joint="curve",
            )

        def rect(x, y, w, h, fill, outline=None, width=1):
            d.rectangle(
                tuple(round(v * S) for v in (x, y, x + w, y + h)),
                fill=fill,
                outline=outline,
                width=width * S,
            )

        def dot(x, y, r, color, edge=None):
            d.ellipse(
                tuple(round(v * S) for v in (x - r, y - r, x + r, y + r)),
                fill=color,
                outline=edge,
                width=2 * S,
            )

        rect(0, 0, W, 132, INK)
        label(60, 39, "DD-FEM    /    NONLINEAR SOLID MECHANICS", 21, "#86d9db", True)
        label(58, 89, "Self-contact in a 1,000-strut lattice", 48, "white", True)
        status = (
            "Peak compression"
            if i == 16 and not t
            else ("Unloading" if i >= 16 else "Compression")
        )
        if i == 32:
            status = "Unloaded"
        label(1856, 43, status, 26, "#bee3e9", True, "rm")
        label(1856, 93, f"{strain:.2f}%", 46, "white", True, "rm")
        line([(601, 171), (601, 975)])
        line([(1220, 171), (1220, 975)])
        label(54, 187, "Full lattice", 33, INK, True)
        label(54, 228, "10 tiers  ·  50 opposing pairs per tier", 23, MUTED)
        # Render every surface brick at twice display resolution.
        pic = np.full((665 * S, 550 * S, 3), [246, 248, 250], dtype=np.uint8)
        depth = np.full(pic.shape[:2], -1e9, np.float32)
        colors = np.tile(np.array([35, 144, 158], np.uint8), (500, 1))
        colors[engaged] = [242, 99, 41]
        angle = -0.41 - 0.16 * np.cos(phase * 2 * np.pi)
        if self.solid:
            self.draw_mesh(pic, depth, colors, angle, i, t)
        else:
            self.render(
                pic.shape[1],
                pic.shape[0],
                *(a.ctypes.data for a in [pic, depth, positions, heights, colors]),
                angle,
            )
        im.paste(Image.fromarray(pic), (25 * S, 247 * S))
        # Mark the selected corner on the same projection as the C renderer.
        px, py, pz = positions[PAIR, 12 if self.solid else 37] + [
            18,
            13,
            117 + heights[PAIR] - 64.5,
        ]
        c, s = np.cos(angle), np.sin(angle)
        sx = 300 + (665 / 142) * (c * px - s * py)
        sy = 579.5 + (665 / 142) * (
            np.sin(0.235) * (s * px + c * py) - np.cos(0.235) * pz
        )
        line([(sx, sy), (sx + 40, sy - 25), (sx + 78, sy - 25)], INK, 2)
        dot(sx, sy, 6, INK, "white")
        label(sx + 84, sy - 25, "Detail", 18, INK, True)
        for xx, col, txt in [
            (56, TEAL, "Open"),
            (184, ORANGE, "Contact"),
            (340, "#5c7492", "Solid plates" if self.solid else "Connections"),
        ]:
            dot(xx, 946, 9, col)
            label(xx + 21, 946, txt, 23, INK, True)
        label(647, 187, "Top corner pair", 33, INK, True)
        label(
            647,
            228,
            (
                "Outer section relative to the lower plate"
                if self.solid
                else "Midsection relative to the lower junction"
            ),
            23,
            MUTED,
        )

        def section_view(ox, oy, scale, refz, box, mesh):
            x0, y0, w, h = box
            tile = Image.new("RGB", (w * S, h * S), "white" if not mesh else BG)
            pen = ImageDraw.Draw(tile)

            def path(pts, sign):
                return [
                    (
                        round((ox - x0 + sign * x * scale) * S),
                        round((oy - y0 - (z - refz) * scale) * S),
                    )
                    for x, z in pts
                ]

            for sign in [-1, 1]:
                face = path(np.vstack((section[0], section[2, ::-1])), sign)
                pen.polygon(face, fill="#f8b394" if closed else "#8ed3d7")
                for q in section:
                    pen.line(
                        path(q, sign),
                        fill="#cd724d" if closed else "#398c99",
                        width=2 * S,
                    )
                for k in range(25):
                    pen.line(
                        path(section[:, k], sign),
                        fill="#de8761" if closed else "#5cafb6",
                        width=S,
                    )
                pen.line(face + [face[0]], fill=accent, width=3 * S, joint="curve")
                if mesh:
                    for q in original[[0, 2]]:
                        p = path(q, sign)
                        for a, b in zip(p, p[1:]):
                            pen.line(
                                [a, ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)],
                                fill="#536779",
                                width=2 * S,
                            )
            im.paste(tile, (x0 * S, y0 * S))

        base, mag = (860, 47) if self.solid else (893, 49)
        section_view(908, base, mag, 0, (628, 256, 565, 661), True)
        ytop = base - section[0, -1, 1] * mag
        rect(697, ytop - 12, 422, 12, "#668095")
        if self.solid:
            plate = self.plate_edge
            d.polygon(
                [((908 + mag * x) * S, (base - mag * z) * S) for x, z in plate],
                fill="#668095",
            )
        else:
            rect(697, 893, 422, 12, "#668095")
        cy = base - cz * mag
        rect(843, cy - 42, 130, 84, None, INK, 2)
        if closed:
            dot(908, cy, 7, ORANGE, "white")
        for x in range(696, 756, 15):
            line([(x, 946), (x + 8, 946)], MUTED, 2)
        label(768, 946, "Undeformed outline", 23, MUTED)
        label(1266, 187, "Contact detail", 33, INK, True)
        label(
            1266,
            228,
            (
                "Outer face at the contact point"
                if self.solid
                else "Center plane through the narrowest gap"
            ),
            23,
            MUTED,
        )
        section_view(1563, 397, 225, cz, (1266, 261, 594, 272), False)
        rect(1266, 261, 594, 272, None, LINE, 2)
        if closed:
            dot(1563, 397, 12, ORANGE, "white")
            # Outward contact reactions on the two opposing inner faces.
            length = 44 + 103 * forces[PAIR] / self.l[:, PAIR].sum(axis=1).max()
            for sign in (-1, 1):
                end = 1563 + sign * (length + 20)
                line([(1563 + sign * 20, 397), (end - sign * 12, 397)], INK, 6)
                d.polygon(
                    [
                        (end * S, 397 * S),
                        ((end - sign * 18) * S, 386 * S),
                        ((end - sign * 18) * S, 408 * S),
                    ],
                    fill=INK,
                )
        else:
            for sign in (-1, 1):
                dot(1563 + sign * cx * 225, 397, 5, TEAL)
        label(1266, 575, "Gap", 23, MUTED)
        label(1555, 575, "Pair contact force", 23, MUTED)
        label(1266, 619, f"{gap:.3f} mm", 34, accent, True)
        label(1555, 619, f"{forces[PAIR]:.2f} N", 34, accent, True)
        line([(1266, 661), (1860, 661)])
        label(
            1266,
            708,
            "Active node pairs" if self.solid else "Pairs in contact",
            28,
            INK,
            True,
        )
        label(
            1860,
            708,
            f"{n:,}" if self.solid else f"{n} / 500",
            31,
            ORANGE if n else TEAL,
            True,
            "rm",
        )
        x0, x1, y0, y1 = 1326, 1844, 910, 762

        ymax = 1500 if self.solid else 500

        def xy(k):
            return (x0 + (x1 - x0) * k / 32, y0 - (y0 - y1) * self.active[k] / ymax)

        for val in (0, ymax // 2, ymax):
            y = y0 - (y0 - y1) * val / ymax
            line([(x0, y), (x1, y)], LINE, 1)
            label(x0 - 12, y, str(val), 20, MUTED, False, "rm")
        curve = [xy(0)]
        for k in range(1, 33):
            left, right = xy(k - 1), xy(k)
            curve.extend(
                [(right[0], left[1]) if k <= 16 else (left[0], right[1]), right]
            )
        line(curve, "#bdcbd4", 4)
        marker = (x0 + (x1 - x0) * (i + t) / 32, y0 - (y0 - y1) * n / ymax)
        line(curve[: 2 * i + 1 + int(i >= 16 and t > 0)] + [marker], TEAL, 4)
        dot(*marker, 8, ORANGE, "white")
        for x, txt, anchor in [
            (x0, "Start", "lm"),
            ((x0 + x1) / 2, "Peak", "mm"),
            (x1, "End", "rm"),
        ]:
            label(x, 945, txt, 21, MUTED, False, anchor)
        line([(54, 993), (1862, 993)])
        warning = self.solid and strain >= 4.0
        label(
            54,
            1034,
            (
                (
                    "Symmetric equilibrium   /   Lateral instability detected from 4% compression"
                    if warning
                    else "Solid plates and struts share mesh nodes   /   Mirror-symmetric compression"
                )
                if self.solid
                else "Gray bars show guided junctions and elastic links schematically."
            ),
            21,
            ORANGE if warning else MUTED,
            warning,
        )
        label(
            1860,
            1034,
            "33 equilibrium states   ·   Motion interpolated between states",
            21,
            MUTED,
            False,
            "rm",
        )
        return im.resize((W, H), Image.Resampling.LANCZOS)

    def trailer(self):
        return ()

    def save(self):
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(self.output),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
            for k, (i, t) in enumerate(self.sequence):
                frame = self.frame(i, t, k / (len(self.sequence) - 1))
                p.stdin.write(frame.tobytes())
                if k == len(self.sequence) // 2:
                    frame.save(self.output.with_suffix(".png"))
                if k % 100 == 0:
                    print(k, len(self.sequence), flush=True)
            for buf in self.trailer():
                p.stdin.write(buf)
            p.stdin.close()
            if p.wait():
                raise RuntimeError("video encoding failed")


if __name__ == "__main__":
    Movie().save()
