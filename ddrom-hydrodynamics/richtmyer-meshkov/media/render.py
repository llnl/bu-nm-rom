"""Render the RMI README from verified, display-only samples. No solver dependencies."""
from argparse import ArgumentParser
from functools import lru_cache
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path

import contourpy
import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FONT = Path(find_spec("matplotlib").origin).parent / "mpl-data" / "fonts" / "ttf"
INK, SLATE, RULE, PAPER = "#132e42", "#455e70", "#c8d5dc", "#ffffff"
BLUE, RED, VIOLET = "#006a7d", "#a44426", "#665290"
GOLD = "#ffce53"
STOPS = ["#115874", "#25869a", "#69b8c1", "#b1d9d4", "#faf2da",
         "#f3cf99", "#e59a6b", "#ce603c", "#a73d2b"]
COLORS = 48
W, H, X, Z, Y = 940, 862, 28, 624, 110
FULL, ZOOM, HEIGHT, STEP = 576, 288, 144, 179
RATIO = 3
DX, DY = ZOOM/(HEIGHT*RATIO), 1/RATIO
LABELS = ["Fine DG", "Coarse DG", "POD DD-FEM", "Hybrid autoencoder DD-FEM"]
# Every other saved time until t=4.4, then all frames including fold onset at t=4.7.
SELECTION = [*range(0, 88, 2), *range(88, 105)]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def packet(folder):
    meta = json.loads((folder / "source.json").read_text())
    require(digest(folder / "tracer.npz") == meta["tracer_sha256"], "Packet hash")
    require(np.array_equal(meta["times"], np.linspace(0, 5.2, 105)), "Time levels")
    with np.load(folder / "tracer.npz", allow_pickle=False) as arrays:
        data = {key: arrays[key] for key in arrays.files}
    require(len(meta["cases"]) == len(LABELS), "Panel count")
    for k, record in enumerate(meta["cases"]):
        nx, ny = record["grid"]
        field = data[f"field{k}"]
        require(record["row"] == LABELS[k] and field.shape == (105, ny//2, nx)
                and field.dtype == np.uint8, "Panel metadata")
        require(len(record["marks"]) == len(record["rows"]) == 105, "Fold metadata")
    return meta, data


def rgb(code):
    return [int(code[i:i+2], 16) for i in (1, 3, 5)]


def ramp(n):
    stops = np.asarray([rgb(c) for c in STOPS])
    v = np.linspace(0, len(stops)-1, n)
    return np.rint(np.array([np.interp(v, np.arange(len(stops)), c) for c in stops.T]).T).astype("u1")


@lru_cache(None)
def font(size, bold=False):
    return ImageFont.truetype(str(FONT / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def label(draw, x, y, value, size, color=INK, bold=False, anchor="lm"):
    draw.text((x, y), value, font=font(size, bold), anchor=anchor, fill=color)


def swatch(img, x, y, w, h):
    img.paste(Image.fromarray(np.repeat(ramp(w)[None], h, axis=0)), (x, y))


def frame_palette():
    # One palette throughout the animation avoids visible rescaling, noise or flashes.
    colors = [PAPER, INK, SLATE, RULE, BLUE, RED, VIOLET, GOLD]
    entries = list(ramp(COLORS)) + [rgb(c) for c in colors]
    for color in (INK, SLATE, BLUE, RED, VIOLET):
        entries.extend(np.linspace(rgb(color), rgb(PAPER), 30)[1:-1])
    p = Image.new("P", (1, 1))
    p.putpalette(np.rint(np.vstack(entries + [[255]*3]*(256-len(entries)))).astype("u1").ravel())
    return p


def static(meta):
    img = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    label(d, X, 32, "Richtmyer–Meshkov instability", 30, bold=True)
    label(d, X, 73, "Heavy-fluid mass fraction", 17, SLATE)
    label(d, 284, 73, "0", 16, SLATE, anchor="rm")
    swatch(img, 294, 66, 166, 14)
    label(d, 470, 73, "1", 16, SLATE)
    label(d, W-X, 73, "Common 3× close-up", 17, SLATE, anchor="rm")
    d.line((X, 95, W-X, 95), fill=RULE)
    for k, (case, tint) in enumerate(zip(meta["cases"], (INK, VIOLET, BLUE, RED), strict=True)):
        top = Y + k*STEP
        label(d, X, top+7, case["row"], 18, tint, True)
        nx, ny = case["grid"]
        label(d, X+FULL, top+7, f"{nx} × {ny}", 16, SLATE, anchor="rm")
    d.ellipse((X, 834, X+10, 844), fill=GOLD, outline=INK, width=2)
    label(d, X+20, 839, "Reverse crossings at Y = 0.5 in persistent folds", 15, SLATE)
    label(d, W-X, 839, "Row counts cover both periods", 15, SLATE, anchor="rm")
    return img


def sampled(raw, center, width=ZOOM, height=HEIGHT, dx=DX, dy=DY):
    # Cell-centered, nearest-neighbor display in physical coordinates with y increasing upward.
    n, nx = raw.shape
    x = center + ((np.arange(width)+.5)/width-.5)*dx
    y = .25 + (.5-(np.arange(height)+.5)/height)*dy
    require(x.min() >= 0 and x.max() < 4 and y.min() >= 0 and y.max() < .5, "Zoom range")
    return raw[np.ix_((2*n*y).astype(int), (nx*x/4).astype(int))]


def full(raw, width=FULL, height=HEIGHT):
    n, nx = raw.shape
    x = ((np.arange(width)+.5)*nx/width).astype(int)
    y = (2*n-1-((np.arange(height)+.5)*2*n/height).astype(int)) % n
    return raw[np.ix_(y, x)]


def contour(draw, raw, xy, center, dx, dy, w, h, color, thickness):
    # Interpolate the displayed half-level, separate from the original FP32 fold test.
    ny, nx = raw.shape
    x = 4*(np.arange(nx)+.5)/nx
    y = .5*(np.arange(ny)+.5)/ny
    gen = contourpy.contour_generator(x=(x-center+dx/2)*w/dx, y=(.25+dy/2-y)*h/dy, z=raw)
    for line in gen.lines(127.5):
        points = [tuple(p + xy) for p in line]
        draw.line(points, fill=color, width=thickness)


def movie(meta, data, dest):
    p = frame_palette()
    palette = p.getpalette()
    base = static(meta).quantize(palette=p, dither=Image.Dither.NONE)
    lut = np.rint(np.arange(256)*(COLORS-1)/255).astype("u1")
    ink, gold = COLORS+1, COLORS+7
    durations, frames = [], []
    for i in SELECTION:
        time = meta["times"][i]
        center = meta["zoom_centers_x"][i]
        img = base.copy()
        d = ImageDraw.Draw(img)
        # Rasterize only the moving labels. A palette shared by every frame keeps text sharp.
        def stamp(x, y, width, height, value, size, weight, color):
            layer = Image.new("RGB", (width, height), PAPER)
            label(ImageDraw.Draw(layer), width-1, height//2, value, size, color, weight, "rm")
            img.paste(layer.quantize(palette=p, dither=Image.Dither.NONE), (x-width, y-height//2))
        stamp(W-X, 32, 230, 46, f"t = {time:.2f}", 27, True, INK)
        d.line((X, 95, X+(W-2*X)*time/5.2, 95), fill=COLORS+4, width=3)
        for k, record in enumerate(meta["cases"]):
            top = Y + k*STEP
            y0 = top+22
            count = record["rows"][i]
            stamp(W-X, top+7, ZOOM, 22, f"Persistent fold rows   {count}", 16, bool(count), INK if count else SLATE)
            raw = data[f"field{k}"][i]
            for left, pixels in [(X, full(raw)), (Z, sampled(raw, center))]:
                pane = Image.fromarray(lut[pixels])
                pane.putpalette(palette)
                if left == Z:
                    contour(ImageDraw.Draw(pane), raw, (0, 0), center, DX, DY, ZOOM, HEIGHT, ink, 2)
                img.paste(pane, (left, y0))
            bx = X+center*HEIGHT
            by = y0+.75*HEIGHT
            bw = HEIGHT*DX/2
            bh = HEIGHT*DY/2
            box = (round(bx-bw), round(by-bh), round(bx+bw), round(by+bh))
            d.rectangle(box, outline=ink, width=4)
            d.rectangle((box[0]+1, box[1]+1, box[2]-1, box[3]-1), outline=gold, width=2)
            for xx, yy in record["marks"][i]:
                x = Z+round((xx-center+DX/2)*ZOOM/DX)
                y = y0+round((.25+DY/2-yy)*HEIGHT/DY)
                require(Z+4 <= x < W-X-4 and y0+4 <= y < y0+HEIGHT-4, "Fold marker")
                d.ellipse((x-4, y-4, x+4, y+4), fill=gold, outline=ink, width=1)
        frames.append(img)
        durations.append(120 if time < 4.4 else 160)
    durations[0], durations[-1] = 480, 2400
    frames[0].save(dest, save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, optimize=True, disposal=1)
    expected = [hashlib.sha256(f.convert("RGB").tobytes()).hexdigest() for f in frames]
    return durations, expected


def workflow(meta, data, dest):
    """Trace a sampled donor tile to an active pair of patches in the t=0 partition."""
    s = 2
    width, height = 1040, 1020
    img = Image.new("RGB", (width*s, height*s), PAPER)
    d = ImageDraw.Draw(img)
    colors = ramp(256)
    left, right, xtext, xend = 30, 606, 638, 1010

    def xy(x, y):
        return int(round(s*x)), int(round(s*y))

    def text(x, y, value, size=17, color=INK, bold=False, anchor="lm"):
        pos = xy(x, y)
        font_ = font(size*s, bold)
        a, b, c, e = d.textbbox(pos, value, font=font_, anchor=anchor)
        require(a >= 0 and b >= 0 and c < s*width and e < s*height, value)
        if x == xtext:
            require(c <= s*(xend+8), value)
        label(d, *pos, value, size*s, color, bold, anchor)

    def box(x, y, w, h, outline=INK, line_width=1, fill=None):
        d.rectangle((*xy(x, y), *xy(x+w, y+h)), outline=outline, width=round(line_width*s), fill=fill)

    def line(x, y, x2, y2, color=SLATE, weight=1):
        d.line([xy(x, y), xy(x2, y2)], fill=color, width=max(1, round(s*weight)))

    def arrow(x, y, x2, color=INK):
        sign = 1 if x2 > x else -1
        end = x2 - 8*sign
        line(x, y, end, y, color, 2)
        d.polygon([xy(end, y-5), xy(end, y+5), xy(x2, y)], fill=color)

    def layer(x, y, w, h, field, resize=Image.Resampling.NEAREST):
        img.paste(Image.fromarray(colors[field[::-1]]).resize(xy(w, h), resize), xy(x, y))

    def title(y, number, main):
        line(left, y-32, xend, y-32, RULE, 1)
        text(left, y, number, 20, BLUE, True)
        text(left+48, y, main, 23, INK, True)

    def frame(x, y, w, h):
        box(x-1, y-1, w+2, h+2, INK, 4)
        box(x, y, w, h, GOLD, 2)

    def tile(x, y, field, side):
        nx, ny = field.shape[1], field.shape[0]
        layer(x, y, nx*side, ny*side, field)
        for j in range(1, nx):
            line(x+j*side, y, x+j*side, y+ny*side, PAPER, .8)
        for j in range(1, ny):
            line(x, y+j*side, x+nx*side, y+j*side, PAPER, .8)

    def annotation(x, y, txt):
        text(x, y, txt, 15, SLATE, anchor="mm")

    text(left, 34, "From a local patch to the global flow", 30, bold=True)
    text(left, 70, "Richtmyer–Meshkov instability   /   Sampled DD-FEM", 18, SLATE)
    text(xend, 29, "Heavy-fluid mass fraction Y", 16, SLATE, anchor="rm")
    text(xend-215, 60, "0", 16, SLATE, anchor="rm")
    swatch(img, *xy(xend-205, 54), *xy(183, 12))
    text(xend, 60, "1", 16, SLATE, anchor="rm")

    title(129, "01", "Train on eight smaller shock–interface problems")
    donor = meta["donor"]
    x0, y0 = donor["crop_lower_left_xy"]
    tile_y = data["donor"][y0:y0+4, x0:x0+4]
    text(left, 166, "Donor 01  ·  528 × 192 cells", 17, BLUE, True)
    text(539, 166, "4 × 4 tile", 17, BLUE, True, "mm")
    layer(left, 186, 363, 132, data["donor"], Image.Resampling.BILINEAR)
    bx, by = left + (x0+2)*363/528, 318-(y0+2)*132/192
    frame(bx-5, by-5, 10, 10)
    arrow(404, 252, 456)
    tile(473, 186, tile_y, 33)
    frame(473, 186, 132, 132)
    annotation((left+393)/2, 338, "2.75 × 1    ·    t = %.3f" % donor["time"])
    annotation(539, 338, "1/48 × 1/48")
    text(xtext, 167, "25,600 patches", 19, INK, True)
    text(xtext, 197, "Sample ρ, ρu, ρv, E and ρY.", 17)
    text(xtext, 225, "Fit 68 POD modes. The hybrid", 17)
    text(xtext, 249, "adds a nonlinear residual decoder.", 17)
    text(xtext, 285, "Both maps retain 5 means and", 17)
    text(xtext, 309, "3 analytic modes per tile.", 17)
    text(left, 372, "Both domains use shocked inflow on the left, outflow on the right and periodic top and bottom edges.", 16, SLATE)

    title(432, "02", "Couple neighboring elements on the 4 × 1 domain")
    text(left, 468, "Initial partition  ·  768 × 192 cells", 17, BLUE, True)
    record = meta["cases"][2]
    rich_l, rich_r = record["initial_active_x_range"]
    require([rich_l, rich_r] == meta["cases"][3]["initial_active_x_range"] == [172, 248], "Active band")
    raw = data["field2"][0]
    top = 490
    layer(left, top, 576, 144, np.tile(raw, (2, 1)))
    x1, x2 = left+.75*rich_l, left+.75*rich_r
    for x in range(int(x1), int(x2)+1, 3):
        line(x, top, x, top+144, "#7695a6", .5)
    for y in range(top, top+145, 3):
        line(x1, y, x2, y, "#7695a6", .5)
    for x in (x1, x2):
        line(x, top, x, top+144, PAPER, 1.5)
    for x in range(left, right-6, 13):
        line(x, top+72, x+6, top+72, PAPER, 1)
    # One true vertical trial column with the six cardinal sample locations in each period.
    cx = left+111
    for k in range(2):
        line(cx, top+72*k, cx, top+72*(k+1)-1, PAPER, 1.2)
        for n in range(6):
            cy = top+144-(k*96+16*n+.5)*.75
            d.ellipse((*xy(cx-2.5, cy-2.5), *xy(cx+2.5, cy+2.5)), fill=GOLD, outline=INK, width=1)
    # The yellow locator encloses the actual tile and its right-hand neighbor.
    tx, ty = 208, 20
    frame(left+tx*.75-3, top+144-(ty+4)*.75-4, 12, 11)
    text(left+18, top+33, "Rank 5", 16, PAPER, True)
    text(left+18, top+102, "6 samples", 14, PAPER)
    text(381, top+33, "Repeated period", 16, PAPER)
    text(381, top+102, "Rank 5", 16, PAPER, True)
    annotation((left+right)/2, 655, "19 × 24 active tiles in one period at t = 0")
    annotation((left+right)/2, 681, "Quiet columns use transverse POD. The active band moves.")
    text(xtext, 468, "One shared HLLC flux", 17, BLUE, True)
    tile(704, 490, raw[ty:ty+4, tx:tx+8], 30)
    frame(704, 490, 120, 120)
    box(824, 490, 120, 120, INK, 1.5)
    line(824, 487, 824, 613, INK, 4)
    line(824, 487, 824, 613, PAPER, 1)
    text(766, 634, "−F", 18, BLUE, True, "mm")
    text(884, 634, "+F", 18, RED, True, "mm")
    arrow(820, 635, 790, BLUE)
    arrow(828, 635, 860, RED)
    annotation(824, 669, "Opposite contributions to the two tiles")

    title(746, "03", "Advance all five conserved fields and reconstruct Y")
    text(left, 781, "Assembled POD result  ·  t = 5.20", 17, BLUE, True)
    raw = data["field2"][-1]
    layer(left, 804, 576, 144, np.tile(raw, (2, 1)), Image.Resampling.BILINEAR)
    for period in (0, 1):
        for xx, yy in record["marks"][-1]:
            x, y = left+144*xx, 948-(period*.5+yy)*144
            d.ellipse((*xy(x-2.5, y-2.5), *xy(x+2.5, y+2.5)), fill=GOLD, outline=INK, width=2)
    annotation((left+right)/2, 973, "12 persistent fold rows across the two periods")
    text(xtext, 781, "Two stages per time step", 18, INK, True)
    text(xtext, 814, "SSPRK2 advances the tile and", 17)
    text(xtext, 839, "column states with projected fluxes.", 17)
    text(xtext, 878, "Decode one 768 × 96 period, then", 17)
    text(xtext, 903, "repeat it to recover the full domain.", 17)
    text(xtext, 942, "Y = tracer mass / density", 18, BLUE, True)
    text(xtext, 970, "105 outputs from t = 0 to 5.2", 16, SLATE)
    preview = img.resize((1560, 1530), Image.Resampling.LANCZOS)
    preview.quantize(colors=256, dither=Image.Dither.NONE).save(dest, optimize=True)


def decoded_frames(path, durations):
    """Check every composited RGB frame, the dynamic field regions and the loop reset."""
    hashes = []
    field_hashes = [[] for _ in LABELS]
    with Image.open(path) as src:
        require(src.format == "GIF" and src.size == (W, H), "Animated image geometry")
        require(src.n_frames == len(durations) and src.info["loop"] == 0, "Frame count or loop")
        for i, duration in enumerate(durations):
            src.seek(i)
            require(src.info["duration"] == duration, "Frame timing")
            rgb_frame = src.convert("RGB")
            hashes.append(hashlib.sha256(rgb_frame.tobytes()).hexdigest())
            for k in range(len(LABELS)):
                top = Y+k*STEP+22
                area = rgb_frame.crop((X, top, X+FULL, top+HEIGHT))
                field_hashes[k].append(hashlib.sha256(area.tobytes()).hexdigest())
        src.seek(0)
        reset = hashlib.sha256(src.convert("RGB").tobytes()).hexdigest()
    require(hashes[0] == reset and len(set(hashes)) == len(durations), "Frame reset or duplicates")
    require(all(len(set(fields)) >= .95*len(durations) for fields in field_hashes), "Static field")
    return hashes, [len(set(fields)) for fields in field_hashes]


def verify(folder, root):
    meta, _ = packet(folder)
    record = json.loads((root / "render.json").read_text())
    require(record["renderer_sha256"] == digest(Path(__file__)), "Renderer mismatch")
    require(record["source_sha256"] == digest(folder / "source.json"), "Source mismatch")
    require(record["times"] == [meta["times"][i] for i in SELECTION], "Frame selection")
    require(record["times"][0] == 0 and record["times"][-1] == 5.2 and
            len(record["times"]) == len(record["duration_ms"]), "Horizon or timing count")
    require(record["detail_center_x"] == [meta["zoom_centers_x"][i] for i in SELECTION]
            and record["detail_scale"] == RATIO and record["scale"] == [0, 1], "Shared display")
    for k, case in enumerate(meta["cases"]):
        require(case["rows"][-1] == (0 if k == 1 else 12), "Persistent rows")
        require(case["persistent_onset"] == (None if k == 1 else 4.7), "Fold onset")
    for name in ("rmi.gif", "workflow.png"):
        require(digest(root / name) == record["sha256"][name], name)
    with Image.open(root / "workflow.png") as src:
        require(src.format == "PNG" and src.size == (1560, 1530), "Workflow geometry")
        src.verify()
    result, counts = decoded_frames(root / "rmi.gif", record["duration_ms"])
    require(result == record["rgb_frame_sha256"] and counts == record["distinct_fields"],
            "Rendered fields differ")
    print(f"Verified {len(result)} RGB frames, four field series {counts}, "
          f"{sum(record['duration_ms'])/1000:.2f} s, infinite loop, correct reset and workflow PNG")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, default=HERE / "packet")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="Fresh output directory")
    action.add_argument("--verify", type=Path, help="Verify a previously rendered directory")
    args = parser.parse_args()
    if args.verify is not None:
        verify(args.packet, args.verify)
        return
    meta, data = packet(args.packet)
    args.out.mkdir(exist_ok=False, parents=True)
    workflow(meta, data, args.out / "workflow.png")
    elapsed, expected = movie(meta, data, args.out / "rmi.gif")
    actual, counts = decoded_frames(args.out / "rmi.gif", elapsed)
    require(actual == expected, "The decoded GIF differs from the rendering")
    record = dict(source_sha256=digest(args.packet / "source.json"), renderer_sha256=digest(Path(__file__)),
                  times=[meta["times"][i] for i in SELECTION], duration_ms=elapsed,
                  rgb_frame_sha256=actual, distinct_fields=counts, loop=0, scale=[0, 1], colors=COLORS,
                  detail_scale=RATIO, detail_size=[DX, DY], detail_center_y=.25,
                  detail_center_x=[meta["zoom_centers_x"][i] for i in SELECTION],
                  font_sha256={f.name: digest(f) for f in [FONT / "DejaVuSans.ttf", FONT / "DejaVuSans-Bold.ttf"]},
                  numpy=np.__version__, pillow=PIL.__version__, contourpy=contourpy.__version__,
                  sha256={f: digest(args.out / f) for f in ("rmi.gif", "workflow.png")})
    (args.out / "render.json").write_text(json.dumps(record, indent=2) + "\n")
    verify(args.packet, args.out)


if __name__ == "__main__":
    main()
