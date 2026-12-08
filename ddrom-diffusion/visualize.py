"""Render a synchronized 1D diffusion comparison from saved experiment arrays."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.animation import PillowWriter
import numpy as np
from PIL import Image


FOM = "#24629B"
ROM = "#C14C24"
ERROR = "#684089"
STYLE = {
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#D5DCE5",
    "axes.labelcolor": "#263646",
    "text.color": "#263646",
    "savefig.facecolor": "white",
}


def load_results(directory):
    keys = ("t", "x", "full", "reduced", "interfaces", "singular_values",
            "local_x", "local_basis", "local_snapshots")
    with np.load(directory / "results.npz", allow_pickle=False) as archive:
        values = {key: archive[key] for key in keys}
    t, x, local_x = (values[key] for key in ("t", "x", "local_x"))
    for axis in (t, x, local_x):
        if axis.ndim != 1 or len(axis) < 2 or not np.all(np.diff(axis) > 0):
            raise ValueError("Expected strictly increasing time and spatial nodes")
    if any(values[key].shape != (len(t), len(x)) for key in ("full", "reduced")):
        raise ValueError("Full and reduced data must have shape (time, spatial node)")
    snapshots, basis = (values[key] for key in ("local_snapshots", "local_basis"))
    if (snapshots.ndim != 2 or snapshots.shape[1] != len(local_x) or len(snapshots) == 0
            or basis.ndim != 2 or basis.shape[0] != len(local_x) or basis.shape[1] == 0):
        raise ValueError("Local snapshots or basis do not match local spatial nodes")
    if not all(np.isfinite(value).all() for value in values.values()):
        raise ValueError("Visualization arrays must be finite")
    return values


def l2_norm(values, x):
    """Integrate the square of each piecewise-linear field exactly."""
    left, right = values[..., :-1], values[..., 1:]
    return np.sqrt(np.sum(np.diff(x) * (left * left + left * right + right * right) / 3, axis=-1))


def error_history(values):
    error = l2_norm(values["reduced"] - values["full"], values["x"])
    reference = l2_norm(values["full"], values["x"])
    valid = reference > 0
    relative = np.divide(100 * error, reference, out=np.full_like(error, np.nan), where=valid)
    return error, relative


def mark_interfaces(ax, values, *, zoom=False):
    x = values["x"]
    locations = np.ravel(values["interfaces"])
    alpha = .8 if zoom or len(locations) <= 12 else .25
    width = 1.0 if zoom or len(locations) <= 12 else .55
    for location in locations:
        if x[0] < location < x[-1]:
            ax.axvline(location, linestyle=":", color="#8695A4", linewidth=width, alpha=alpha, zorder=0)


def compare(ax, values, index, *, zoom=False):
    x = values["x"]
    fom, = ax.plot(x, values["full"][index], color=FOM, lw=2.2, label="Full-order FEM")
    rom, = ax.plot(x, values["reduced"][index], color=ROM, lw=1.8, ls="--",
                   label="DD-FEM reduced")
    mark_interfaces(ax, values, zoom=zoom)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylabel("Solution")
    ax.grid(axis="y", alpha=.65)
    ax.legend(loc="upper right", frameon=True, fontsize=10)
    return fom, rom


def zoom_window(values, tile_count=6):
    x = values["x"]
    interfaces = np.ravel(values["interfaces"])
    interior = interfaces[(x[0] < interfaces) & (interfaces < x[-1])]
    boundaries = np.unique(np.r_[x[0], interior, x[-1]])
    right = boundaries[min(tile_count, len(boundaries) - 1)]
    index = min(np.searchsorted(x, right), len(x) - 1)
    if not np.isclose(x[index], right, rtol=0, atol=1e-12):
        raise ValueError("Expected tile boundaries on full-domain spatial nodes")
    return {**values, "x": x[:index + 1], "full": values["full"][:, :index + 1],
            "reduced": values["reduced"][:, :index + 1]}


def animate(values, directory, maximum_frames, *, zoom=False):
    t, x, full, reduced = (values[key] for key in ("t", "x", "full", "reduced"))
    signed = reduced - full
    _, relative = error_history(values)
    indices = np.rint(np.linspace(0, len(t) - 1, min(len(t), maximum_frames))).astype(int)
    fig, (solution_ax, error_ax) = plt.subplots(
        2, 1, sharex=True, figsize=(9.5, 5.7), height_ratios=(1.55, 1), layout="constrained")
    title = "One-dimensional diffusion"
    if zoom:
        title += f" | Interface zoom, x = {x[0]:g}–{x[-1]:g}"
    fig.suptitle(title, fontsize=17, fontweight="semibold")
    fom, rom = compare(solution_ax, values, 0, zoom=zoom)
    lo = float(min(full.min(), reduced.min()))
    hi = float(max(full.max(), reduced.max()))
    padding = .10 * (hi - lo) or .10 * (abs(hi) or 1)
    solution_ax.set_ylim(lo - padding, hi + padding)
    time_label = solution_ax.text(.015, .92, "", ha="left", va="top", transform=solution_ax.transAxes,
                                  bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
    error_line, = error_ax.plot(x, signed[0], color=ERROR, lw=1.8)
    error_ax.axhline(0, color="#596C80", linewidth=.8, zorder=0)
    mark_interfaces(error_ax, values, zoom=zoom)
    limit = 1.10 * float(np.abs(signed).max()) or 1.0
    error_ax.set(ylim=(-limit, limit), xlabel="Position", ylabel="Reduced − full")
    error_ax.grid(axis="y", alpha=.65)
    error_ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useMathText=True)
    stem = "interface_zoom" if zoom else "full_vs_reduced"
    path = directory / f"{stem}.gif"
    temporary = directory / f".{stem}.tmp.gif"
    writer = PillowWriter(fps=12, metadata={"title": title})
    try:
        with writer.saving(fig, temporary, dpi=115):
            for index in indices:
                fom.set_ydata(full[index])
                rom.set_ydata(reduced[index])
                error_line.set_ydata(signed[index])
                time = f"t = {t[index]:.4g}"
                if np.isfinite(relative[index]):
                    region = "Window relative" if zoom else "Relative"
                    time += f"    {region} L² error {relative[index]:.3g}%"
                time_label.set_text(time)
                writer.grab_frame()
        with Image.open(temporary) as gif:
            if gif.n_frames != len(indices):
                raise ValueError(f"Expected {len(indices)} GIF frames, found {gif.n_frames}")
            gif.seek(gif.n_frames - 1)
            gif.load()
        temporary.replace(path)
    finally:
        plt.close(fig)
    print(f"Saved {path} ({len(indices)} verified frames)", flush=True)


def overview(values, directory):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.1), layout="constrained")
    fig.suptitle("Local training and full-domain evaluation", fontsize=17, fontweight="semibold")
    samples_ax, basis_ax, solution_ax, error_ax = axes.flat
    snapshots, basis, local_x, t = (values[key] for key in ("local_snapshots", "local_basis", "local_x", "t"))
    sample_ids = np.rint(np.linspace(0, len(snapshots) - 1, min(24, len(snapshots)))).astype(int)
    samples_ax.plot(local_x, snapshots[sample_ids].T, color=FOM, alpha=.32, lw=1.1)
    samples_ax.set(title="Local training snapshots", xlabel="Local position", ylabel="Snapshot value")
    for mode in range(min(4, basis.shape[1])):
        basis_ax.plot(local_x, basis[:, mode], lw=1.7, label=f"Mode {mode + 1}")
    basis_ax.set(title=f"Local POD basis (rank {basis.shape[1]})", xlabel="Local position",
                 ylabel="Mode amplitude")
    basis_ax.legend(ncols=2, frameon=False, fontsize=9)
    index = len(t) // 2
    compare(solution_ax, values, index)
    solution_ax.set(title=f"Full-domain solution at t = {t[index]:.4g}", xlabel="Position")
    _, relative = error_history(values)
    error_ax.plot(t, relative, color=ERROR, lw=2)
    error_ax.set(title="Full-domain relative error", xlabel="Time", ylabel="Relative L² error (%)")
    for ax in (samples_ax, basis_ax, error_ax):
        ax.grid(alpha=.65)
    path = directory / "overview.png"
    fig.savefig(path, dpi=190)
    plt.close(fig)
    with Image.open(path) as png:
        png.verify()
    print(f"Saved {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Run directory containing results.npz")
    parser.add_argument("--maximum-frames", type=int, default=90)
    args = parser.parse_args()
    if args.maximum_frames < 2:
        parser.error("--maximum-frames must be at least 2")
    values = load_results(args.directory)
    with plt.rc_context(STYLE):
        animate(values, args.directory, args.maximum_frames)
        animate(zoom_window(values), args.directory, args.maximum_frames, zoom=True)
        overview(values, args.directory)


if __name__ == "__main__":
    main()
