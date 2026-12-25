"""Animate matched Rayleigh–Taylor FEM and POD solution archives."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

from matplotlib import colormaps, get_data_path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rtflow.crossmesh import Grid


CANVAS = (872, 564)
FIELD = (776, 194)
FIELD_X = (CANVAS[0] - FIELD[0]) // 2
COLOR_COUNT = 128
INK = "#182937"
MUTED = "#425667"
FONT_DIR = Path(get_data_path()) / "fonts/ttf"


def read_trajectory(path):
    summary_path = path.with_name("summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if digest != summary["trajectory_sha256"] or not summary["invariants_passed"]:
        raise ValueError(f"Unverified solution archive: {path}")

    case = summary["case"]
    mesh = Grid(case["n"], case["width"])
    with np.load(path, allow_pickle=False) as data:
        times, concentration = data["times"], data["c"]
    if (times.ndim != 1 or len(times) < 2 or times[0] != 0 or len(times) != summary["saved_frames"]
            or mesh.width != 4 or concentration.shape != (len(times), mesh.concentration_size)
            or not np.isclose(times[-1], summary["T"]) or not np.all(np.diff(times) > 0)
            or not np.all(np.isfinite(concentration))):
        raise ValueError(f"Expected a finite 1 × 4 P1 concentration trajectory: {path}")
    return summary, mesh, times, concentration


def compare_cases(fine, pod):
    fine_metadata, fine_mesh, fine_times, _ = fine
    pod_metadata, pod_mesh, pod_times, _ = pod
    if (fine_metadata.get("family", "fine_fem") != "fine_fem"
            or pod_metadata.get("family") != "pod" or fine_mesh.n < pod_mesh.n):
        raise ValueError("Select a fine FEM trajectory and a POD trajectory on the same or a coarser mesh")
    for key in ("width", "center", "modes"):
        if fine_metadata["case"][key] != pod_metadata["case"][key]:
            raise ValueError(f"Trajectory cases differ in {key}")
    for key in ("physics", "delta"):
        if fine_metadata[key] != pod_metadata[key]:
            raise ValueError(f"Trajectory metadata differ in {key}")
    # Use every other saved time and retain the final state for the inline asset.
    fine_indices = np.r_[np.arange(0, len(fine_times) - 1, 2), len(fine_times) - 1]
    expected_times, pod_indices = fine_times, fine_indices
    if pod_metadata.get("animation_frame_subset") is True:
        source_sha = pod_metadata.get("source_trajectory_sha256", "")
        if (pod_metadata.get("source_saved_frames") != len(fine_times)
                or not isinstance(source_sha, str) or len(source_sha) != 64
                or any(digit not in "0123456789abcdef" for digit in source_sha)):
            raise ValueError("The POD animation subset must identify its full source trajectory")
        expected_times, pod_indices = fine_times[fine_indices], np.arange(len(pod_times))
    if expected_times.shape != pod_times.shape or not np.allclose(expected_times, pod_times, rtol=0, atol=1e-11):
        raise ValueError("The two solutions must have common saved times")
    return fine_indices, pod_indices


def sampler(grid, pixels=FIELD):
    """Sample the native P1 field on pixel centers with the same periodic seam."""
    width, height = pixels
    nx = grid.n * grid.width
    x = (np.arange(width) + 0.5) * (nx / width)
    y = (np.arange(height)[::-1] + 0.5) * (grid.n / height)
    i, j = x.astype(int)[None, :], y.astype(int)[:, None]
    tx, ty = x[None, :] - i, y[:, None] - j
    left, right = i, (i + 1) % nx
    lower, upper = j * nx, (j + 1) * nx
    # The native triangles share their lower-left to upper-right diagonal.
    corner = np.where(tx >= ty, lower + right, upper + left)
    w0, w1, w2 = 1 - np.maximum(tx, ty), np.abs(tx - ty), np.minimum(tx, ty)

    def sample(concentration):
        return (0.5 + w0 * concentration[lower + left] + w1 * concentration[corner]
                + w2 * concentration[upper + right])

    return sample


def palette_image():
    colors = colormaps["RdBu_r"](np.linspace(0, 1, COLOR_COUNT))[:, :3]
    colors = np.rint(255 * colors).astype(np.uint8)
    grays = np.rint(np.linspace(0, 255, 256 - COLOR_COUNT)).astype(np.uint8)
    palette = Image.new("P", (1, 1))
    palette.putpalette(np.vstack((colors, np.repeat(grays[:, None], 3, axis=1))).ravel().tolist())
    return palette


def make_frame_template(fine_grid, pod_grid, rank, palette):
    frame = Image.new("RGB", CANVAS, "white")
    draw = ImageDraw.Draw(frame)
    strong = ImageFont.truetype(str(FONT_DIR / "DejaVuSans-Bold.ttf"), 17)
    small = ImageFont.truetype(str(FONT_DIR / "DejaVuSans.ttf"), 14)
    heading = ImageFont.truetype(str(FONT_DIR / "DejaVuSans-Bold.ttf"), 25)
    draw.text((FIELD_X, 15), "Rayleigh–Taylor instability", fill=INK, font=heading)
    draw.text((FIELD_X, 53), "Fine FEM reference", fill=INK, font=strong)
    draw.text((FIELD_X, 284), f"POD DD-FEM · rank {rank}", fill=INK, font=strong)
    draw.text((FIELD_X + FIELD[0], 54), f"{fine_grid.n} × {fine_grid.n * fine_grid.width} cells",
              fill=MUTED, font=small, anchor="rt")
    draw.text((FIELD_X + FIELD[0], 285), f"{pod_grid.n} × {pod_grid.n * pod_grid.width} cells",
              fill=MUTED, font=small, anchor="rt")

    for position in (77, 308):
        draw.rectangle((FIELD_X - 1, position - 1, FIELD_X + FIELD[0], position + FIELD[1]), outline=INK)
    draw.text((FIELD_X, 528), "1 × 4 domain", fill=INK, font=small, anchor="lm")
    draw.text((258, 528), "Heavy-fluid fraction", fill=INK, font=small, anchor="lm")
    bar_x, bar_y, bar_width = 412, 521, 320
    ramp = np.rint(np.linspace(0, COLOR_COUNT - 1, bar_width)).astype(np.uint8)
    bar = Image.fromarray(np.tile(ramp, (14, 1)))
    bar.putpalette(palette.getpalette())
    frame.paste(bar.convert("RGB"), (bar_x, bar_y))
    for fraction, label in ((0, "0"), (0.5, "0.5"), (1, "1")):
        draw.text((bar_x + int(fraction * bar_width), 539), label, fill=INK, font=small, anchor="mt")
    return frame, strong


def render(fine_path, pod_path, output):
    fine = read_trajectory(fine_path)
    pod = read_trajectory(pod_path)
    fine_indices, pod_indices = compare_cases(fine, pod)
    _, fine_grid, times, fine_fields = fine
    pod_metadata, pod_grid, _, pod_fields = pod
    palette = palette_image()
    template, time_font = make_frame_template(fine_grid, pod_grid, pod_metadata["learned_rank"], palette)
    sample_fine, sample_pod = sampler(fine_grid), sampler(pod_grid)
    frames = []
    for fine_index, pod_index in zip(fine_indices, pod_indices, strict=True):
        canvas = template.copy()
        draw = ImageDraw.Draw(canvas)
        draw.text((FIELD_X + FIELD[0], 21), f"t = {times[fine_index]:.2f}", fill=INK, font=time_font, anchor="rt")
        for y, fraction in ((77, sample_fine(fine_fields[fine_index])), (308, sample_pod(pod_fields[pod_index]))):
            colors = np.rint(np.clip(fraction, 0, 1) * (COLOR_COUNT - 1)).astype(np.uint8)
            image = Image.fromarray(colors)
            image.putpalette(palette.getpalette())
            canvas.paste(image.convert("RGB"), (FIELD_X, y))
        frames.append(canvas.quantize(palette=palette, dither=Image.Dither.NONE))

    duration = [160] * len(frames)
    duration[0], duration[-1] = 390, 850
    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(output, format="GIF", save_all=True, append_images=frames[1:], duration=duration,
                   loop=0, disposal=1, optimize=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fine", type=Path, required=True, help="fine FEM trajectory.npz")
    parser.add_argument("--pod", type=Path, required=True, help="POD DD-FEM trajectory.npz")
    parser.add_argument("--output", type=Path, default=Path("results/rt_rollup.gif"))
    args = parser.parse_args()
    render(args.fine, args.pod, args.output)


if __name__ == "__main__":
    main()
