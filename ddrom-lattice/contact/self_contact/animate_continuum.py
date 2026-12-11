"""Display the actual deformed exterior faces including all nine meshed plates."""

import json
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from continuum import ROOT, Mesh
from animate_stack import (
    Movie,
    native,
    timeline,
    font,
    FPS,
    W,
    H,
    S,
    INK,
    MUTED,
    TEAL,
    BG,
    LINE,
)
from solid import arch


class SolidMovie(Movie):
    output = ROOT / "DD-FEM-1000-solid-plates.mp4"
    solid = True

    def __init__(self):
        g = Mesh(1, 1, 10)
        source = ROOT / "optimized"
        data = np.load(source / "solution1000.npz")
        self.benchmark = json.loads((source / "benchmark1000.json").read_text())
        audit = json.loads((source / "audit1000.json").read_text())
        rows = self.benchmark["steps"]["optimized"]
        strain = np.array([r["strain"] for r in rows])
        self.peak = int(np.argmax(strain))
        self.peak_strain = 100 * strain[self.peak]
        self.errors = audit["errors"][self.peak]
        self.times = {
            k: float(np.median(v)) for k, v in self.benchmark["times"].items()
        }
        self.runs = len(self.benchmark["times"]["optimized"])
        self.ratio = self.times["fem"] / self.times["optimized"]
        self.gain = self.times["previous"] / self.times["optimized"]
        np.testing.assert_allclose(self.ratio, self.benchmark["speedup"]["fem"])
        ref = np.load(ROOT / "fem10.npz")
        np.testing.assert_array_equal(data["l"] > 1e-8, ref["l"] > 1e-8)
        mesh = np.load(ROOT / "mesh1000.npz")
        self.v = data["u"].reshape(33, -1, 3)
        self.h = np.repeat(
            self.v[:, [nodes[0] for nodes, _ in g.parts[1::2]], 2], 50, axis=1
        )
        self.u = np.repeat(
            self.v[:, np.array([nodes for nodes, _ in g.parts[1::2]])], 50, axis=1
        )
        self.u[:, :, :, 2] -= self.h[:, :, None]
        self.l = np.repeat(data["l"].reshape(33, 10, 69), 50, axis=1)
        self.x = arch(2)[0]
        self.active = self.count = (self.l > 1e-8).sum(axis=(1, 2))
        np.testing.assert_array_equal(
            self.count, [r["active"] for r in audit["checks"]]
        )
        np.testing.assert_allclose(
            self.l.sum(axis=(1, 2)),
            [
                r["contact_N"] * 50 if "contact_N" in r else r["contact"] * 50
                for r in rows
            ],
            atol=1e-8,
        )
        self.sequence = list(timeline())
        self.surface = native(True)
        self.xyz = mesh["x"]
        self.sign = mesh["sign"]
        self.map = np.unique(mesh["ids"], return_index=True)[1]
        quads = np.array(
            [
                [0, 1, 3, 2],
                [4, 5, 7, 6],
                [0, 1, 5, 4],
                [2, 3, 7, 6],
                [0, 2, 6, 4],
                [1, 3, 7, 5],
            ]
        )
        faces = mesh["e"][:, quads].reshape(-1, 4)
        _, first, cnt = np.unique(
            np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
        )
        f = first[cnt == 1]
        self.faces = np.ascontiguousarray(faces[f], dtype=np.int32)
        column, element = np.divmod(f // 6, len(g.e))
        self.owner = np.ascontiguousarray(
            np.where(
                element < g.nplate, 500, 50 * ((element - g.nplate) // 192) + column
            ),
            dtype=np.int32,
        )
        assert (
            0 <= self.owner.min()
            and self.owner.max() <= 500
            and self.faces.max() < len(self.xyz)
        )
        tile = g.tiles[-1].reshape(19, 7, 3)[:, 1, :]
        self.edge = np.r_[tile[:, 2], tile[::-1, 0]]
        self.rest = g.x[self.edge][:, [0, 2]] - [0, 117]

    def frame(self, i, t, phase):
        image = super().frame(i, t, phase)
        # Keep the result visible even when a presenter pauses before the end card.
        d = ImageDraw.Draw(image)
        for x, heading, value in (
            (943, "CYCLE SPEEDUP VS. FEM", f"{self.ratio:.2f}×"),
            (
                1270,
                f"GLOBAL DISPL. ERROR AT {self.peak_strain:g}%",
                f"{100*self.errors['global_u']:.5f}%",
            ),
        ):
            d.line((x - 25, 27, x - 25, 102), fill="#526d7f", width=2)
            d.text((x, 42), heading, font=font(9, True), fill="#bee3e9", anchor="lm")
            d.text((x, 85), value, font=font(19, True), fill="white", anchor="lm")
        return image

    def results_card(self):
        image = Image.new("RGB", (W * S, H * S), BG)
        d = ImageDraw.Draw(image)

        def label(x, y, text, size, color=INK, bold=False, anchor="lm"):
            d.text(
                (x * S, y * S), text, font=font(size, bold), fill=color, anchor=anchor
            )

        def rect(x, y, w, h, color):
            d.rectangle((x * S, y * S, (x + w) * S, (y + h) * S), fill=color)

        rect(0, 0, W, 194, INK)
        label(76, 50, "DD-FEM    /    1,000-STRUT SOLID LATTICE", 24, "#86d9db", True)
        label(74, 124, f"{self.ratio:.2f}× faster than full FEM", 61, "white", True)
        label(78, 260, "Compression and unloading", 43, bold=True)
        label(
            78,
            321,
            f"Median time for the 33-state cycle over {self.runs} runs",
            28,
            MUTED,
        )
        rect(949, 241, 2, 566, LINE)
        for j, (key, name, color) in enumerate(
            (
                ("fem", "Full FEM", "#70899b"),
                ("previous", "Previous DD-FEM", "#6c9dab"),
                ("optimized", "Optimized DD-FEM", TEAL),
            )
        ):
            y = 427 + 128 * j
            label(78, y - 25, name, 32, bold=key == "optimized")
            label(868, y - 25, f"{self.times[key]:.3f} s", 32, bold=True, anchor="rm")
            rect(78, y + 13, 790, 16, "#dce6ea")
            rect(78, y + 13, 790 * self.times[key] / self.times["fem"], 16, color)
        label(78, 779, f"{self.gain:.2f}× faster than previous DD-FEM", 29, TEAL, True)
        label(1018, 260, "Accuracy at peak compression", 43, bold=True)
        label(
            1018,
            321,
            f"Relative error against full FEM at {self.peak_strain:g}% compression",
            28,
            MUTED,
        )
        for j, (key, name) in enumerate(
            (
                ("global_u", "Global displacement"),
                ("local_u", "Local strut displacement"),
                ("plate_u", "Plate displacement"),
                ("reaction", "Top reaction force"),
                ("multiplier", "Contact multipliers"),
            )
        ):
            y = 413 + j * 75
            label(1018, y, name, 32)
            label(1838, y, f"{100*self.errors[key]:.5f}%", 33, TEAL, True, "rm")
            rect(1018, y + 34, 820, 1, LINE)
        label(
            1018,
            779,
            "All contact decisions matched FEM at all 33 states.",
            27,
            INK,
            True,
        )
        rect(0, 858, W, 222, "#e6eef2")
        label(78, 918, "What the timings cover", 30, INK, True)
        label(
            78,
            970,
            "Both solvers use horizontal mirror symmetry. Timings include solver setup and field recovery for the representative column.",
            27,
        )
        label(
            78,
            1022,
            "The simulation follows symmetric equilibrium. Full FEM detected lateral instability at 4% compression.",
            27,
            MUTED,
        )
        return image.resize((W, H), Image.Resampling.LANCZOS)

    def trailer(self):
        frame = self.results_card().tobytes()
        return (frame for _ in range(9 * FPS))

    def draw_mesh(self, pic, depth, colors, angle, i, t):
        u = self.v[i] if not t else (1 - t) * self.v[i] + t * self.v[i + 1]
        v = np.ascontiguousarray(
            self.xyz + (u * self.sign[:, None]).reshape(-1, 3)[self.map]
        )
        self.plate_edge = (
            self.rest
            + u[self.edge][:, [0, 2]]
            - [0, (1 - t) * self.h[i, -1] + t * self.h[min(i + 1, 32), -1]]
        )
        palette = np.vstack([colors, np.uint8([107, 135, 164])])
        if self.surface(
            pic.shape[1],
            pic.shape[0],
            pic.ctypes.data,
            depth.ctypes.data,
            v.ctypes.data,
            len(v),
            self.faces.ctypes.data,
            self.owner.ctypes.data,
            len(self.faces),
            palette.ctypes.data,
            angle,
        ):
            raise MemoryError("surface projection")


if __name__ == "__main__":
    movie = SolidMovie()
    final = movie.output
    with tempfile.TemporaryDirectory(dir=final.parent) as td:
        movie.output = Path(td) / final.name
        movie.save()
        movie.output.replace(final)
        movie.output.with_suffix(".png").replace(final.with_suffix(".png"))
