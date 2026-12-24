"""Draw the README workflow from archived donor PNGs and evaluated P2 curl fields."""

from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from matplotlib import colormaps, image, pyplot
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Rectangle
import numpy as np


FIG_WIDTH, FIG_HEIGHT = 11.6, 8.65
INK, MUTED, TEAL = "#142e3b", "#405863", "#096962"
GRID, LIGHT = "#819da2", "#eef5f4"
CROP, EDGE = "#ffbd33", "#8f4100"
PALETTE = "RdBu_r"
LIMIT = 35.
LOCAL_FILES = ("train_00_t4.png", "train_05_t4.png", "training_patch_t4.png")
GLOBAL_CASE = "ae_n60_m6_r40_tanh_k96_s3"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def training_panels(directory, fixtures):
    manifest_path = directory / "training_images.json"
    manifest = read_json(manifest_path)
    basis = read_json(fixtures / "summary.json")
    model = read_json(fixtures / "model.json")
    if not manifest["catalog_sha256"] == basis["donor_manifest_sha256"] == model["donor_manifest_sha256"]:
        raise ValueError("Training imagery and frozen fixtures use different donor catalogs")
    if manifest["colormap"] != PALETTE:
        raise ValueError("The donor panels use a different color map")
    rows = {record["file"]: record for record in manifest["images"]}
    images = []
    for name in LOCAL_FILES:
        record, path = rows[name], directory / name
        if digest(path) != record["png_sha256"] or record["time"] != 4. or record["color_limit"] != LIMIT:
            raise ValueError(f"Invalid source panel {path}")
        images.append(image.imread(path))
    extent = rows[LOCAL_FILES[-1]]["extent"]
    np.testing.assert_array_equal(extent, [.4, .5, .2, .3])
    if digest(fixtures / "basis.npz") != basis["basis_sha256"] or digest(fixtures / "model.npz") != model["model_sha256"]:
        raise ValueError("Frozen fixture bytes do not match their manifests")
    return images, extent, model["model_sha256"], digest(manifest_path)


def solution_panels(directory, model_hash):
    manifest_path = directory / "inputs.json"
    manifest = read_json(manifest_path)
    path = directory / "fields.npz"
    if digest(path) != manifest["fields_sha256"]:
        raise ValueError("Archived global raster hash differs from the render manifest")
    panels, records = [], []
    with np.load(path, allow_pickle=False) as archive:
        steps, = np.flatnonzero(np.isclose(archive["times"], 6., rtol=0., atol=1e-12))
        for width in (4, 8):
            index, = [i for i, row in enumerate(manifest["cases"][str(width)]) if row["id"] == GLOBAL_CASE]
            record = manifest["cases"][str(width)][index]
            if (record["artifact_sha256"] != model_hash or record["mesh_rows_columns"] != [60, 60*width]
                    or record["patch_cells"] != 6 or record["learned_coordinates"] != 40):
                raise ValueError(f"Unexpected archived autoencoder configuration for width {width}")
            raster = archive[f"width{width}"][index, steps].copy()
            if not np.isfinite(raster).all():
                raise ValueError(f"Invalid vorticity raster for width {width}")
            panels.append(raster)
            records.append(record)
    return panels, records, digest(manifest_path)


def add_axes(figure, x, y, width, height):
    return figure.add_axes([x / FIG_WIDTH, y / FIG_HEIGHT, width / FIG_WIDTH, height / FIG_HEIGHT])


def label(figure, x, y, text, size=11.5, color=INK, bold=False):
    figure.text(x / FIG_WIDTH, y / FIG_HEIGHT, text, fontsize=size, color=color,
                weight="bold" if bold else "normal", va="center")


def divider(figure, y):
    figure.add_artist(Line2D(
        [.38 / FIG_WIDTH, 11.22 / FIG_WIDTH], [y / FIG_HEIGHT] * 2,
        transform=figure.transFigure, color="#c7d8da", linewidth=.8,
    ))


def image_axes(figure, x, y, width, height, pixels, extent, **kwargs):
    ax = add_axes(figure, x, y, width, height)
    ax.imshow(pixels, extent=extent, interpolation="nearest", **kwargs)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(GRID)
        spine.set_linewidth(.7)
    return ax


def patch(ax, extent, fill=False):
    left, right, bottom, top = extent
    ax.add_patch(Rectangle((left, bottom), right - left, top - bottom,
                           facecolor=CROP if fill else "none", edgecolor=CROP, linewidth=2.1, zorder=3))


def tile_grid(figure, x, y, panel_width, width, extent):
    ax = add_axes(figure, x, y, panel_width, panel_width / width)
    ax.set_facecolor(LIGHT)
    ax.set_xlim(0., width)
    ax.set_ylim(0., 1.)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.vlines(np.arange(1, 10 * width) / 10, 0., 1., color=GRID, linewidth=.38)
    ax.hlines(np.arange(1, 10) / 10, 0., width, color=GRID, linewidth=.38)
    for spine in ax.spines.values():
        spine.set_color(GRID)
        spine.set_linewidth(.8)
    patch(ax, extent, fill=True)
    _, right, bottom, top = extent
    ax.plot([right, right], [bottom, top], color=EDGE, linewidth=2.2, zorder=4)
    return ax


def draw(output, training, extent, solutions, global_records, provenance):
    pyplot.rcParams["font.family"] = "DejaVu Sans"
    figure = pyplot.figure(figsize=(FIG_WIDTH, FIG_HEIGHT), facecolor="white")
    label(figure, .38, 8.31, "Local training and extended-domain DD-FEM", size=21, bold=True)
    label(figure, .38, 7.79, "1   Train on periodic KH donors and freeze the tile models", size=14, color=TEAL, bold=True)

    x_positions = (.38, 2.16, 4.40)
    names = ("Training donor 00", "Training donor 05", "One training crop")
    donors = []
    for x, name, pixels, domain in zip(x_positions, names, training, ((0, 1, 0, 1),) * 2 + (extent,), strict=True):
        label(figure, x, 7.46, name, bold=True)
        donors.append(image_axes(figure, x, 5.66, 1.60, 1.60, pixels, domain, origin="upper"))
    patch(donors[0], extent)
    for spine in donors[-1].spines.values():
        spine.set_color(CROP)
        spine.set_linewidth(2.1)
    label(figure, .38, 5.42, "1 × 1 donor domains, periodic in x and y", size=10.8, color=MUTED)
    label(figure, .38, 5.18, "128 × 128 P₂/P₁ FEM vorticity at t = 4", size=10.8, color=MUTED)
    label(figure, 4.40, 5.42, "Curl of the zero-trace", size=10.8, color=MUTED)
    label(figure, 4.40, 5.18, "velocity increment at t = 4", size=10.8, color=MUTED)

    card = add_axes(figure, 6.49, 5.23, 4.73, 2.33)
    card.set_axis_off()
    card.add_patch(Rectangle((0., 0.), 1., 1., facecolor=LIGHT, edgecolor="#c7d8da"))
    label(figure, 6.70, 7.25, "0.1 × 0.1 tile on the 60 × 60 grid", size=13, bold=True)
    label(figure, 6.70, 6.90, "6 × 6 cells, 96,000 snapshots from 8 donors", size=11.4, color=MUTED)
    label(figure, 6.70, 6.49, "Frozen POD basis   basis.npz", size=12, bold=True)
    label(figure, 6.70, 6.14, "Frozen autoencoder   model.npz", size=12, bold=True)
    label(figure, 6.70, 5.75, "40 learned + 3 analytic coordinates per tile", size=11, color=MUTED)
    label(figure, 6.70, 5.45, "Reuse both models without retraining", size=11, color=TEAL, bold=True)

    divider(figure, 4.94)
    label(figure, .38, 4.65, "2   Assemble the same tile geometry on both global domains", size=14, color=TEAL, bold=True)
    for x, panel_width, width in ((.38, 3.55, 4), (4.12, 7.10, 8)):
        label(figure, x, 4.28, f"1 × {width} domain  ·  10 × {10 * width} periodic tiles", bold=True)
        grid = tile_grid(figure, x, 3.23, panel_width, width, extent)
    edge = ConnectionPatch(
        xyA=(extent[1], (extent[2] + extent[3]) / 2), coordsA=grid.transData,
        xyB=(4.83 / FIG_WIDTH, 3.00 / FIG_HEIGHT), coordsB=figure.transFigure,
        color=EDGE, linewidth=1.1, arrowstyle="<-",
    )
    figure.add_artist(edge)
    label(figure, .38, 2.99, "Highlighted tiles match the training crop", size=10.6, color=MUTED)
    label(figure, 4.93, 2.99, "Shared edge at x = 0.50, y = 0.20–0.30 with P₂ velocity and P₁ pressure traces",
          size=10.1, color=EDGE)

    divider(figure, 2.73)
    label(figure, .38, 2.46, "3   Advance the assembled flow and reconstruct its vorticity", size=14, color=TEAL, bold=True)
    label(figure, .38, 2.15, "From the projected initial velocity, IMEX BDF2 solves tile coordinates and the shared velocity and pressure traces.",
          size=11.1, color=MUTED)
    for x, panel_width, width, pixels, record in zip(
            (.38, 4.12), (3.55, 7.10), (4, 8), solutions, global_records, strict=True):
        rows, columns = record["mesh_rows_columns"]
        label(figure, x, 1.83, f"1 × {width} domain  ·  {rows} × {columns} cells", size=10.5, bold=True)
        image_axes(figure, x, .76, panel_width, panel_width / width, pixels, (0, width, 0, 1),
                   origin="lower", cmap=PALETTE, norm=Normalize(-LIMIT, LIMIT))

    scale = add_axes(figure, 4.46, .42, 3.10, .116)
    ColorbarBase(scale, cmap=colormaps[PALETTE], norm=Normalize(-LIMIT, LIMIT),
                 orientation="horizontal", ticks=[-LIMIT, 0., LIMIT])
    scale.tick_params(length=2, labelsize=9.5, colors=MUTED)
    label(figure, .38, .47, "Vorticity ω and crop curl share this scale", size=10.5, color=MUTED)
    label(figure, 8.19, .47, "Autoencoder DD-FEM at t = 6", size=10.5, color=MUTED)
    description = json.dumps({
        "donor_image_manifest_sha256": provenance[0],
        "global_sample_manifest_sha256": provenance[1],
        "global_cases": [{
            "id": record["id"],
            "mesh_rows_columns": record["mesh_rows_columns"],
            "raster_source_sha256": record["raster_source_sha256"],
            "benchmark_trajectory_sha256": record["benchmark_trajectory_sha256"],
        } for record in global_records],
    })
    with output.open("xb") as stream:
        figure.savefig(stream, format="png", dpi=132, metadata={"Description": description})
    pyplot.close(figure)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--training-images", type=Path, required=True, help="Archive holding training_images.json and donor PNGs")
    parser.add_argument("--global-fields", type=Path, required=True, help="Archive holding inputs.json and fields.npz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fixtures = Path(__file__).resolve().parent / "fixtures"
    training, extent, model_hash, training_hash = training_panels(args.training_images, fixtures)
    solutions, records, fields_hash = solution_panels(args.global_fields, model_hash)
    draw(args.output, training, extent, solutions, records, (training_hash, fields_hash))


if __name__ == "__main__":
    main()
