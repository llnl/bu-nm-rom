#!/usr/bin/env python3
"""Create one animation.mp4 beside every discovered solution.npz."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Sequence
from zipfile import BadZipFile

MPL_CACHE = Path(tempfile.gettempdir()) / "ddrom_burgers_matplotlib"
MPL_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation, writers
from matplotlib.ticker import MaxNLocator, MultipleLocator
import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from ddom_burgers.grid import CellCenteredGrid
from ddom_burgers.indexing import StateLayout, SubdomainLayout

INTERVAL_MS = 100


def ffmpeg_extra_args() -> list[str]:
    args = ["-pix_fmt", "yuv420p"]
    threads = os.environ.get("FFMPEG_THREADS")
    if threads:
        args.extend(["-threads", threads])
    return args


def find_solutions(source: str | Path) -> tuple[Path, ...]:
    path = Path(source).expanduser().resolve()
    if path.is_file():
        solutions = (path,) if path.name == "solution.npz" else ()
    elif path.is_dir():
        solutions = tuple(
            solution
            for solution in sorted(path.rglob("solution.npz"))
            if solution.is_file()
        )
    else:
        raise FileNotFoundError(f"Path does not exist: {path}")
    if not solutions:
        raise FileNotFoundError(f"No solution.npz found under: {path}")
    return solutions


def _load_summary(summary_path: Path) -> dict[str, object]:
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"summary.json is required beside solution.npz: {summary_path}"
        )
    try:
        value = json.loads(summary_path.read_text(encoding="utf-8"))
        json.dumps(value, allow_nan=False)
    except (OSError, UnicodeError, TypeError, ValueError) as exc:
        raise ValueError(
            f"cannot read animation summary {summary_path}: {exc}"
        ) from exc
    if not isinstance(value, dict):
        raise ValueError(
            f"animation summary must contain a JSON object: {summary_path}"
        )
    return value


def _solution_string(
    solution: np.lib.npyio.NpzFile,
    name: str,
    solution_path: Path,
) -> str:
    if name not in solution.files:
        raise ValueError(f"{solution_path}: missing solution field {name!r}")
    value = np.asarray(solution[name])
    if value.ndim != 0:
        raise ValueError(f"{solution_path}: {name} must be a string scalar")
    scalar = value.item()
    if isinstance(scalar, bytes):
        try:
            result = scalar.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"{solution_path}: {name} must contain UTF-8 text"
            ) from exc
    elif isinstance(scalar, str):
        result = scalar
    else:
        raise ValueError(f"{solution_path}: {name} must be a string scalar")
    if not result:
        raise ValueError(f"{solution_path}: {name} must be nonempty")
    return result


def _solution_numeric_array(
    solution: np.lib.npyio.NpzFile,
    name: str,
    solution_path: Path,
) -> np.ndarray:
    if name not in solution.files:
        raise ValueError(f"{solution_path}: missing solution field {name!r}")
    value = np.asarray(solution[name])
    if value.dtype.kind not in "iuf":
        raise ValueError(f"{solution_path}: {name} must be a real numeric array")
    result = np.ascontiguousarray(value, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{solution_path}: {name} contains nonfinite values")
    return result


def load_animation_data(
    solution_path: str | Path,
) -> tuple[
    np.ndarray,
    np.ndarray,
    CellCenteredGrid,
    StateLayout,
    SubdomainLayout,
]:
    """Load one validated FOM or DD-ROM trajectory without its source config."""

    resolved_solution = Path(solution_path).expanduser().resolve()
    if not resolved_solution.is_file():
        raise FileNotFoundError(
            f"solution.npz is not a regular file: {resolved_solution}"
        )
    summary_path = resolved_solution.with_name("summary.json")
    summary = _load_summary(summary_path)

    summary_status = summary.get("status")
    if summary_status != "completed":
        raise ValueError(
            f"{summary_path}: status must be 'completed', got {summary_status!r}"
        )

    case_record = summary.get("case")
    if not isinstance(case_record, dict):
        raise ValueError(f"{summary_path}: case must be a JSON object")
    summary_case_id = case_record.get("id")
    if not isinstance(summary_case_id, str) or not summary_case_id:
        raise ValueError(f"{summary_path}: case.id must be a nonempty string")

    config_record = summary.get("config")
    if not isinstance(config_record, dict):
        raise ValueError(f"{summary_path}: config must be a JSON object")
    summary_config_sha256 = config_record.get("sha256")
    if not isinstance(summary_config_sha256, str) or not summary_config_sha256:
        raise ValueError(f"{summary_path}: config.sha256 must be a nonempty string")

    grid_record = summary.get("grid")
    if not isinstance(grid_record, dict):
        raise ValueError(f"{summary_path}: grid must be a JSON object")
    if grid_record.get("scalar_ordering") != "x-fast_C-order":
        raise ValueError(f"{summary_path}: unsupported grid.scalar_ordering")
    if grid_record.get("state_ordering") != "component-major_[u;v]":
        raise ValueError(f"{summary_path}: unsupported grid.state_ordering")
    try:
        grid = CellCenteredGrid(
            x_min=grid_record["x_min"],
            x_max=grid_record["x_max"],
            y_min=grid_record["y_min"],
            y_max=grid_record["y_max"],
            Nx=grid_record["Nx"],
            Ny=grid_record["Ny"],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{summary_path}: invalid grid metadata: {exc}") from exc
    state_layout = StateLayout(Nx=grid.Nx, Ny=grid.Ny)
    if grid_record.get("state_size") != state_layout.state_size:
        raise ValueError(
            f"{summary_path}: grid.state_size must equal {state_layout.state_size}"
        )

    decomposition_record = summary.get("decomposition")
    if not isinstance(decomposition_record, dict):
        raise ValueError(f"{summary_path}: decomposition must be a JSON object")
    if decomposition_record.get("sid_order") != "sx+sy*nsub_x":
        raise ValueError(f"{summary_path}: unsupported decomposition.sid_order")
    try:
        subdomains = SubdomainLayout(
            grid,
            nsub_x=decomposition_record["nsub_x"],
            nsub_y=decomposition_record["nsub_y"],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"{summary_path}: invalid decomposition metadata: {exc}"
        ) from exc
    if decomposition_record.get("nsub") != subdomains.nsub:
        raise ValueError(
            f"{summary_path}: decomposition.nsub must equal {subdomains.nsub}"
        )

    try:
        loaded = np.load(resolved_solution, allow_pickle=False)
    except (BadZipFile, EOFError, OSError, TypeError, ValueError) as exc:
        raise ValueError(
            f"cannot read animation solution {resolved_solution}: {exc}"
        ) from exc
    if not isinstance(loaded, np.lib.npyio.NpzFile):
        raise ValueError(
            f"animation solution must be an NPZ archive: {resolved_solution}"
        )
    with loaded as solution:
        solution_status = _solution_string(solution, "status", resolved_solution)
        solution_case_id = _solution_string(solution, "case_id", resolved_solution)
        solution_config_sha256 = _solution_string(
            solution,
            "config_sha256",
            resolved_solution,
        )
        times = _solution_numeric_array(solution, "times", resolved_solution)
        requested_times = _solution_numeric_array(
            solution,
            "requested_times",
            resolved_solution,
        )
        states = _solution_numeric_array(solution, "states", resolved_solution)
        initial_state = _solution_numeric_array(
            solution,
            "initial_state",
            resolved_solution,
        )

    if solution_status != summary_status:
        raise ValueError(
            f"{resolved_solution}: solution status does not match summary status"
        )
    if solution_case_id != summary_case_id:
        raise ValueError(
            f"{resolved_solution}: solution case_id does not match summary case.id"
        )
    if solution_config_sha256 != summary_config_sha256:
        raise ValueError(
            f"{resolved_solution}: config_sha256 does not match summary config.sha256"
        )
    if times.ndim != 1 or times.size == 0:
        raise ValueError(f"{resolved_solution}: times must have nonempty shape (T,)")
    if requested_times.ndim != 1 or not np.array_equal(times, requested_times):
        raise ValueError(
            f"{resolved_solution}: completed times must equal requested_times"
        )
    if np.any(np.diff(times) <= 0.0):
        raise ValueError(f"{resolved_solution}: times must be strictly increasing")
    expected_state_shape = (times.size, state_layout.state_size)
    if states.ndim != 2 or states.shape != expected_state_shape:
        raise ValueError(
            f"{resolved_solution}: states must have shape {expected_state_shape}, "
            f"got {states.shape}"
        )
    if initial_state.ndim != 1 or initial_state.shape != (state_layout.state_size,):
        raise ValueError(
            f"{resolved_solution}: initial_state must have shape "
            f"({state_layout.state_size},), got {initial_state.shape}"
        )
    if not np.array_equal(states[0], initial_state):
        raise ValueError(
            f"{resolved_solution}: initial_state must equal states[0] exactly"
        )

    times.setflags(write=False)
    states.setflags(write=False)
    return times, states, grid, state_layout, subdomains


def render_animation(solution_path: Path) -> Path:
    times, states, grid, state_layout, subdomains = load_animation_data(solution_path)

    u_limit = max(
        float(np.max(np.abs(states[:, state_layout.u_slice]))),
        np.finfo(float).eps,
    )
    v_limit = max(
        float(np.max(np.abs(states[:, state_layout.v_slice]))),
        np.finfo(float).eps,
    )
    speed = np.hypot(
        states[:, state_layout.u_slice],
        states[:, state_layout.v_slice],
    )
    speed_limit = max(float(np.max(speed)), np.finfo(float).eps)
    u, v = state_layout.unpack(states[0])
    extent = (grid.x_min, grid.x_max, grid.y_min, grid.y_max)
    domain_width = grid.x_max - grid.x_min
    domain_height = grid.y_max - grid.y_min
    tick_values = MaxNLocator(nbins=6).tick_values(
        0.0, max(domain_width, domain_height)
    )
    tick_interval = float(tick_values[1] - tick_values[0])

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), constrained_layout=True)
    images = [
        axes[0].imshow(
            u, origin="lower", extent=extent, aspect="equal",
            cmap="RdBu_r", vmin=-u_limit, vmax=u_limit,
        ),
        axes[1].imshow(
            v, origin="lower", extent=extent, aspect="equal",
            cmap="RdBu_r", vmin=-v_limit, vmax=v_limit,
        ),
        axes[2].imshow(
            np.hypot(u, v), origin="lower", extent=extent, aspect="equal",
            cmap="viridis", vmin=0.0, vmax=speed_limit,
        ),
    ]
    for axis, image, label in zip(axes, images, ("u", "v", "speed")):
        axis.set(title=label, xlabel="x", ylabel="y")
        axis.set_xlim(grid.x_min, grid.x_max)
        axis.set_ylim(grid.y_min, grid.y_max)
        axis.set_aspect("equal", adjustable="box")
        axis.xaxis.set_major_locator(MultipleLocator(tick_interval))
        axis.yaxis.set_major_locator(MultipleLocator(tick_interval))
        fig.colorbar(image, ax=axis, label=label, shrink=0.8)
        for sx in range(1, subdomains.nsub_x):
            x = grid.x_min + sx * (grid.x_max - grid.x_min) / subdomains.nsub_x
            axis.axvline(x, color="white", linewidth=0.8, alpha=0.65)
        for sy in range(1, subdomains.nsub_y):
            y = grid.y_min + sy * (grid.y_max - grid.y_min) / subdomains.nsub_y
            axis.axhline(y, color="white", linewidth=0.8, alpha=0.65)

    title = fig.suptitle("")

    def update(frame: int):
        u_frame, v_frame = state_layout.unpack(states[frame])
        images[0].set_data(u_frame)
        images[1].set_data(v_frame)
        images[2].set_data(np.hypot(u_frame, v_frame))
        title.set_text(f"frame {frame}/{times.size - 1}, t={times[frame]:.2f}")
        return (*images, title)

    animation = FuncAnimation(
        fig, update, frames=times.size, interval=INTERVAL_MS, blit=False
    )
    output_path = solution_path.with_name("animation.mp4")
    writer = FFMpegWriter(
        fps=max(1, round(1000 / INTERVAL_MS)),
        codec="libx264",
        extra_args=ffmpeg_extra_args(),
    )
    try:
        animation.save(str(output_path), writer=writer, dpi=100)
    finally:
        plt.close(fig)
    return output_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Create animation.mp4 beside every solution.npz under PATH."
    )
    parser.add_argument("path", help="A solution.npz file or a directory to search")
    args = parser.parse_args(argv)

    if not writers.is_available("ffmpeg"):
        parser.error("Matplotlib cannot find ffmpeg")

    solutions = find_solutions(args.path)
    for index, solution_path in enumerate(solutions, start=1):
        print(f"[{index}/{len(solutions)}] Rendering {solution_path}", flush=True)
        output_path = render_animation(solution_path)
        print(f"    Saved {output_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
