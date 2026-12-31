"""Rebuild the 41-frame animation from the archived POD modes and trajectories."""
import csv
from hashlib import sha256

import numpy as np
from PIL import Image, ImageSequence
from matplotlib.patches import Rectangle

from .problem import CASES, DX, OUT, Native, relative
from .training import TRAIN, basis, donor, samples
from . import build, fit as load_modes
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#122D46", "#36536B", "#D5E0EB"
TEAL = "#006F75"
CUT = 32


def replay():
    s = CASES["long"]
    fit = load_modes(archived=True)
    native = Native(s).run(s.field())
    with (OUT / "long/points.csv").open(newline="") as stream:
        measurements = {r["id"]: r for r in csv.DictReader(stream)}
    for rank in (24, 25):
        uid = f"lspg-pod-b4-r12-top8-r{rank}" + ("-direct" if rank == 25 else "")
        recorded = measurements[uid]
        solver = build(s, fit, recorded)
        assert solver.patches == 1408 and solver.dofs == 512*12+896*rank
        prediction = solver.run(s.field())
        assert prediction.shape == native.shape
        error = relative(prediction, native)
        np.testing.assert_allclose(error, float(recorded["fine"]), atol=2e-12, rtol=0)
        print(f"Upper rank {rank} relative to RK3 over 201 saved fields  {error:.9%}")
        if rank==24:
            bottom = prediction[:,:,:CUT].copy()
            baseline = np.linalg.norm(prediction[::5]-native[::5],axis=(1,2))
            baseline /= np.linalg.norm(native[::5],axis=(1,2))
            del prediction
        else:
            np.testing.assert_allclose(prediction[:,:,:CUT],bottom,atol=2e-12,rtol=0)
    # Every fifth saved field is twenty native steps apart.
    return fit, s.times[::5], native[::5].copy(), prediction[::5].copy(), baseline


def draw(path, fit, times, native, reduced, baseline):
    """Arrays in solver (time, x, z) order. All positions on maps are in metres."""
    assert native.shape == reduced.shape == (len(times), 256, 256)
    assert np.isfinite(native).all() and np.isfinite(reduced).all()
    assert baseline.shape == times.shape and np.isfinite(baseline).all()
    assert len(times) > 1 and np.all(np.diff(times) > 0)
    error = abs(native-reduced)
    rel = np.linalg.norm(error, axis=(1, 2))/np.linalg.norm(native, axis=(1, 2))
    source = donor(TRAIN[0])[0]
    low = np.floor(100*min(0, native.min(), reduced.min(), source.min()))/100
    high = np.ceil(100*max(native.max(), reduced.max(), source.max()))/100
    peak = max(.001, np.ceil(error.max()*1000)/1000)
    tracer, difference = mpl.colormaps["viridis"], mpl.colormaps["inferno"]
    aqua, gold = "#44E7F3", "#FFAE42"
    width, height = 1260, 896
    fig = plt.figure(figsize=(width/100, height/100), dpi=100, facecolor="white")

    def label(x, y, text, size=12, color=INK, bold=False, align="left"):
        return fig.text(x/width, 1-y/height, text, va="center", ha=align,
                        fontsize=size, color=color, weight="bold" if bold else "normal")

    def axes(x, y, w, h):
        return fig.add_axes([x/width, 1-(y+h)/height, w/width, h/height])

    def rule(x, y, w=0, h=0):
        fig.add_artist(mpl.lines.Line2D([x/width, (x+w)/width], [1-y/height, 1-(y+h)/height],
                                       color=GRID, transform=fig.transFigure))

    def picture(x, y, w, field, extent, mode=False):
        ax = axes(x, y, w, w*field.shape[1]/field.shape[0])
        span = abs(field).max()
        limits = (-span, span) if mode else (low, high)
        ax.imshow(field.T, origin="lower", interpolation="nearest", extent=extent,
                  cmap="RdBu_r" if mode else tracer, vmin=limits[0], vmax=limits[1])
        ax.set_axis_off()
        return ax

    def outline(ax, x, z, w, h, color, line=2):
        ax.add_patch(Rectangle((x, z), w, h, fill=False, lw=line, ec=color,
                               clip_on=False, zorder=5))

    label(32, 35, "Tracer transport with upper POD rank 25", 21, bold=True)
    clock = label(1224, 35, "", 17, TEAL, True, "right")
    rule(32, 67, 1192)
    rule(596, 86, h=255)
    label(32, 98, "1   Train two local POD bases", 16, bold=True)
    donor_ax = picture(33, 128, 178, source, (0, 6, 0, 6))
    label(122, 325, "6 m × 6 m donor", 12, bold=True, align="center")
    # Each highlighted patch is an actual input row of the local POD fit.
    for y, b, rank, i, j, colour in [(128,8,25,24,32,aqua), (228,4,12,16,24,gold)]:
        patch = source[i:i+b, j:j+b]
        index = (i//b)*(48//b)+j//b
        np.testing.assert_array_equal(patch.ravel(), samples(source, b, b)[index])
        outline(donor_ax, i*DX, j*DX, b*DX, b*DX, colour)
        mode = basis(fit, b, b, rank, "pod")[:, rank-1].reshape(b, b)
        for x, field in [(245,patch), (351,mode)]:
            ax = picture(x, y, 78, field, (0,b,0,b), mode=x==351)
            ax.vlines(np.arange(1,b), 0, b, lw=.45, color="white", alpha=.48)
            ax.hlines(np.arange(1,b), 0, b, lw=.45, color="white", alpha=.48)
            outline(ax, 0, 0, b, b, colour)
        label(337, y+39, "→", 14, MUTED, align="center")
        label(452, y+17, f"{b} × {b} cells", 12.5, bold=True)
        label(452, y+41, f"{b*DX:g} m sides", 12, MUTED)
        label(452, y+65, f"Rank {rank}", 12, MUTED)
    label(284, 325, "Tracer", 11, bold=True, align="center")
    label(390, 325, "Last mode", 11, bold=True, align="center")
    label(32, 355, "12 independent simulations   ·   Periodic flow in x", 12, MUTED)

    label(624, 98, "2   Assemble 1,408 patches on 256 × 256 cells", 16, bold=True)
    # Show an enlarged 8 m by 6 m window. Both grids share the original cells.
    for x, y, w, start, end, top in [(625,126,180,0,32,32), (862,126,240,2,10,6)]:
        field = reduced[0, int(start/DX):int(end/DX), :int(top/DX)]
        ax = picture(x, y, w, field, (start,end,0,top))
        for z0, z1, step, shade in [(4,top,1,aqua), (0,4,.5,gold)]:
            ax.vlines(np.arange(start,end+.1,step), z0, z1, color=shade, alpha=.65, lw=.52)
            ax.hlines(np.arange(z0,z1+.1,step), start, end, color=shade, alpha=.65, lw=.52)
        ax.axhline(4, color="white", lw=1.35)
        if start == 0:
            outline(ax, 2, 0, 8, 6, "white", 1.6)
        else:
            for z, step, shade in [(4,1,aqua),(2.5,.5,gold)]:
                outline(ax, 6-step, z, step, step, shade)
                length = min(.95, step)
                ax.annotate("", (6+length,z+step/2), (6-length,z+step/2),
                            arrowprops=dict(arrowstyle="<->", color="white", lw=2,
                                            mutation_scale=10 if step < 1 else 13), zorder=7)
    label(833, 216, "→", 20, TEAL, align="center")
    label(715, 325, "32 m × 32 m", 12, bold=True, align="center")
    label(982, 325, "Interface at x = 6 m", 12, bold=True, align="center")
    label(1115, 155, "896 tiles", 12, bold=True)
    label(1115, 186, "4 m", 12, MUTED)
    label(1115, 246, "512 tiles", 12, bold=True)
    label(624, 355, "Neighbors read the same tracer values. No vertical flux.", 12, MUTED)
    rule(32, 380, 1192)
    label(32, 410, "3   Advance 28,544 POD coefficients", 16, bold=True)
    relative_label = label(1224, 410, "", 13, TEAL, True, "right")
    panels = []
    for x, heading, seq, cmap, limits in [
            (78, "Native RK3", native, tracer, (low, high)),
            (480, "Joint LSPG  ·  Upper rank 25", reduced, tracer, (low, high)),
            (882, "Absolute difference  ·  cube-root scale", error, difference, (0, peak))]:
        label(x+168, 454, heading, 14, bold=True, align="center")
        ax = axes(x, 478, 336, 336)
        im = ax.imshow(seq[0].T, origin="lower", interpolation="nearest", extent=(0,32,0,32),
                       cmap=cmap, norm=(mpl.colors.PowerNorm(1/3, *limits) if seq is error
                                       else mpl.colors.Normalize(*limits)))
        ax.axhline(4, ls=(0,(4,4)), lw=.95, color="white", alpha=.8)
        ax.set(xticks=[0,8,16,24,32], yticks=[0,4,16,32])
        ax.tick_params(labelsize=10, length=3, colors=MUTED)
        if x == 78:
            ax.set_ylabel("Height z (m)", fontsize=12, color=MUTED)
        else:
            ax.tick_params(labelleft=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        panels.append((im, seq))
    label(34, 869, "Distance x (m)", 11, MUTED)
    for x, w, text, im in [(230,565,"Concentration",panels[0][0]),
                           (880,325,"Absolute error",panels[2][0])]:
        label(x, 869, text, 11.5, bold=True)
        bar = fig.colorbar(im, cax=axes(x+148, 858, w-148, 12), orientation="horizontal",
                           ticks=im.get_clim() if x==230 else [0,peak/8,peak], format="%.3g")
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=10, colors=MUTED, length=0, pad=3)
    frames = []
    for k, t in enumerate(times):
        clock.set_text(f"Time   {t:.2f} s")
        relative_label.set_text(f"Frame error   ·   Upper rank 24   {baseline[k]:.3%}     ·     Upper rank 25   {rel[k]:.3%}")
        for image, seq in panels:
            image.set_data(seq[k].T)
        fig.canvas.draw()
        frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
        if k == 0:
            # Reserve entries across both scalar maps, even if t = 0 uses few.
            palette = frame.quantize(colors=96).getpalette()[:288]
            for cmap in (tracer, difference):
                palette += cmap(np.linspace(0,1,80), bytes=True)[:, :3].ravel().tolist()
            master = Image.new("P", (1,1))
            master.putpalette(palette)
        frames.append(frame.quantize(palette=master, dither=Image.Dither.NONE))
    plt.close(fig)
    path.parent.mkdir(exist_ok=True, parents=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0,
                   duration=[600]+[140]*(len(times)-2)+[1000], optimize=False)
    with Image.open(path) as gif:
        assert gif.info["loop"] == 0 and gif.n_frames == len(times)
        assert len({sha256(im.convert("RGB").tobytes()).digest()
                    for im in ImageSequence.Iterator(gif)}) == len(times)
    print(f"Verified {len(times)} distinct frames in {path.name}")


if __name__ == "__main__":
    draw(OUT/"transport.gif", *replay())
