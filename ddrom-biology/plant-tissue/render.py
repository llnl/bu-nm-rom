"""Render solved quasi-static states, with linear interpolation for playback."""

from tissue import X, m, aspect, rim, np, json, Path, tri
from PIL import Image, ImageDraw, ImageFont
import matplotlib.font_manager as fm
import subprocess, functools

data = np.load("fields.npz")
summary = json.loads(Path("results.json").read_text())
n = summary["cells_per_side"]
origin = data["centers"][:, None, :]
load = data["pressure"]
hr = np.load("hyper_fields.npz")
metrics = json.loads(Path("interface_results.json").read_text())
latest = np.load("interface_fields.npz")
A, B = latest["full"], latest["hyper"]
ids = hr["ids"]
N = len(A)
A = np.concatenate([np.zeros_like(A[:1]), A])
B = np.concatenate([np.zeros_like(B[:1]), B])
navy = "#102f43"
teal = "#00776f"
gray = "#435f70"
S = 2
W, H = 1600, 900


@functools.cache
def font(size, bold):
    return ImageFont.truetype(
        fm.findfont(
            fm.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
        ),
        size * S,
    )


def text(x, y, msg, size=20, color=navy, bold=False, anchor="la"):
    d.text((x * S, y * S), msg, font=font(size, bold), fill=color, anchor=anchor)


def rect(x, y, w, h, color):
    d.rectangle((x * S, y * S, (x + w) * S, (y + h) * S), fill=color)


def poly(P, color):
    d.polygon([tuple(a) for a in (P * S).astype(int).tolist()], fill=color)


def line(P, color, width=1):
    d.line(
        [tuple(a) for a in (P * S).astype(int).tolist()],
        fill=color,
        width=round(width * S),
    )


def tint(z):
    a = np.array([[218, 239, 232], [68, 182, 164], [10, 104, 122], [28, 58, 101]])
    u = np.clip(z, 0, 1) * 3
    i = min(2, int(u))
    return tuple(((1 - u + i) * a[i] + (u - i) * a[i + 1]).astype(int))


def sheet(coords, levels):
    for P in coords:
        poly(P[:m], "#adc9c3")
    for P, v in zip(coords, levels):
        poly(P[rim], tint(v))


def frame(t):
    global d
    im = Image.new("RGB", (W * S, H * S), "#f6faf9")
    d = ImageDraw.Draw(im)
    rect(0, 0, W, 9, teal)
    text(50, 36, "LEADS    /    TASK 1.2     •     HYBRID ALGORITHMS", 18, teal, True)
    text(48, 75, "From 9 cells to 900 with hyper-reduced DD-FEM", 43, navy, True)
    text(
        50,
        141,
        "Plant-inspired elastic tissue   /   The upper cells experience more pressure than the lower cells.",
        24,
        gray,
    )
    rect(45, 206, 305, 466, "#e4efec")
    text(65, 227, "Local training", 25, teal, True)
    text(65, 269, "3 × 3 cells, 28 loads", 19)
    train = data["training"]
    org = np.array([[i * aspect, j] for j in range(3) for i in range(3)])[:, None, :]
    sheet((X + org + train) * [36, -36] + [104, 438], [0.085 / load.max()] * 9)
    k = min(N - 1, int(t * N))
    b = t * N - k
    rect(65, 463, 260, 1, "#abcac3")
    text(65, 478, f"{len(ids)} of {len(tri)} triangles", 20, navy, True)
    text(65, 508, "Same samples in each cell", 16, gray)
    cell = X + (1 - b) * B[k, -1] + b * B[k + 1, -1]
    image = (cell - cell.mean(0)) * [86, -86] + [197, 600]
    for face in image[tri]:
        line(np.vstack([face, face[0]]), "#739894", 0.65)
    for cx, cy in image[tri[ids]].mean(1):
        d.ellipse(
            ((cx - 1.8) * S, (cy - 1.8) * S, (cx + 1.8) * S, (cy + 1.8) * S),
            fill="#b33e0b",
        )
    for j, (seq, name) in enumerate([(A, "Full FEM"), (B, "Hyper-reduced DD-FEM")]):
        x = 390 + j * 600
        text(x, 224, name, 26, navy, True)
        text(
            x,
            267,
            f"{summary[['full','reduced'][j]]['free_dofs']:,} free unknowns",
            19,
            gray,
        )
        U = seq[k] * (1 - b) + seq[k + 1] * b
        base = [x + 10, 610]
        scale = 474 / (n * aspect)
        coords = (origin + X + U) * [scale, -scale] + base
        sheet(coords, load * t / load.max())
        rect(base[0] - 4, base[1] - scale * n, 4, scale * n, navy)
        for y in np.arange(base[1] - scale * n, base[1], 11):
            line(np.array([[base[0] - 4, y], [base[0] - 11, y + 7]]), navy, 1.5)
        line(
            np.array(
                [
                    base,
                    [base[0] + 474, 610],
                    [base[0] + 474, 610 - 474 / aspect],
                    [base[0], 610 - 474 / aspect],
                ]
            ),
            "#d3833b",
            1.4,
        )
    rect(45, 690, 1510, 1, "#c5d7d4")
    text(50, 711, f"Pressure ramp   {t:.0%}", 20, navy, True)
    rect(50, 754, 300, 8, "#d6e6e2")
    rect(50, 754, 300 * t, 8, teal)
    text(391, 708, "Low", 18, gray)
    for i in range(200):
        rect(440 + i, 712, 1, 15, tint(i / 199))
    text(652, 708, "High pressure", 18, gray)
    rect(392, 758, 43, 3, "#d3833b")
    text(449, 746, "Unloaded outline", 18, gray)
    text(984, 708, "30 × 30 cells   /   100× training area", 22, teal, True)
    text(984, 746, "Left edge fixed   •   True deformation scale", 18, gray)
    rect(0, 794, W, 106, navy)
    text(
        48,
        814,
        f"{metrics['matched_speedup']:.2f}× vs optimized FEM",
        25,
        "white",
        True,
    )
    text(
        540,
        814,
        f"{metrics['hyper']['relative_L2'][-1]:.2%} final displacement error",
        25,
        "white",
        True,
    )
    text(
        1165,
        814,
        f"{metrics['full']['median_seconds']:.3f} s  vs  {metrics['hyper']['median_seconds']:.3f} s",
        25,
        "white",
        True,
    )
    text(
        50,
        859,
        f"{metrics['improvement']:.2f}× vs prior DD-FEM   •   {N} quasi-static steps, interpolated for playback   •   Online times exclude training and setup",
        17,
        "#c2ddd9",
    )
    return im.resize((W, H), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    frame(1).save("comparison.png")
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1600x900",
            "-r",
            "15",
            "-i",
            "-",
            "-vcodec",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "Plant-Tissue-DD-FEM.mp4",
        ],
        stdin=subprocess.PIPE,
    )
    for t in np.linspace(0, 1, 121):
        buf = frame(t).tobytes()
        proc.stdin.write(buf)
    for _ in range(40):
        proc.stdin.write(buf)
    proc.stdin.close()
    assert proc.wait() == 0
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-i",
            "Plant-Tissue-DD-FEM.mp4",
            "-filter_complex",
            "fps=7,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=bayer",
            "-loop",
            "0",
            "preview.gif",
        ],
        check=True,
    )
