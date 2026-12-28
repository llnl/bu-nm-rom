"""Measure persistent tracer overturn in synchronized Richtmyer–Meshkov runs."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


LEVEL = 0.5
EXCURSION = 0.02
MIN_BRANCH_WIDTH = 0.010
MIN_TRANSVERSE_WIDTH = 0.015
MIN_CONSECUTIVE_FRAMES = 3


def load_run(path):
    """Read one archived DG trajectory and form its native-grid mass fraction."""
    path = Path(path)
    with (path / "summary.json").open() as stream:
        summary = json.load(stream)
    with np.load(path / "trajectory.npz", allow_pickle=False) as archive:
        times = archive["times"]
        state = archive["states"]
    cfg = summary["config"]
    if state.shape != (len(times), cfg["ny"], cfg["nx"], 5):
        raise ValueError(f"Unexpected trajectory dimensions in {path}")
    if len(times) != cfg["frames"] or not np.isclose(times[-1], cfg["final_time"]):
        raise ValueError(f"Incomplete trajectory in {path}")
    return summary, times, state[..., 4] / state[..., 0]


def diagnose(fraction, dx, dy):
    """Find reverse crossings bracketed by persistent high and low tracer lobes."""
    high = fraction >= LEVEL
    raw = (high[..., :-1] & ~high[..., 1:]).any(axis=-1)
    resolved = np.zeros_like(raw)
    branches = {}
    for frame, row_index in zip(*np.nonzero(raw), strict=True):
        above = high[frame, row_index]
        row = fraction[frame, row_index]
        changes = np.flatnonzero(above[:-1] != above[1:]) + 1
        for left, turn, right in zip(changes[:-2], changes[1:-1], changes[2:], strict=True):
            if not above[left] or above[turn]:
                continue
            if min(turn - left, right - turn) * dx < MIN_BRANCH_WIDTH:
                continue
            high_excursion = float(row[left:turn].max()) - LEVEL
            low_excursion = LEVEL - float(row[turn:right].min())
            if min(high_excursion, low_excursion) < EXCURSION:
                continue
            resolved[frame, row_index] = True
            branches.setdefault((frame, row_index), []).append({
                "x_bounds": [float(left * dx), float(right * dx)],
                "turn_x": float(turn * dx),
                "high_excursion": high_excursion,
                "low_excursion": low_excursion,
            })

    min_rows = math.ceil(MIN_TRANSVERSE_WIDTH / dy)
    starts = np.logical_and.reduce([np.roll(resolved, -j, axis=1) for j in range(min_rows)])
    spatial = np.logical_or.reduce([np.roll(starts, j, axis=1) for j in range(min_rows)])
    window_count = len(spatial) - MIN_CONSECUTIVE_FRAMES + 1
    if window_count < 1:
        raise ValueError("At least three synchronized saved frames are required")
    temporal_starts = np.logical_and.reduce([
        spatial[j:j + window_count] for j in range(MIN_CONSECUTIVE_FRAMES)
    ])
    persistent = np.zeros_like(spatial)
    for j in range(MIN_CONSECUTIVE_FRAMES):
        persistent[j:j + window_count] |= temporal_starts
    return raw, resolved, spatial, persistent, branches


def track(times, mask, dy):
    count = np.count_nonzero(mask, axis=1)
    active = np.flatnonzero(count)
    return {
        "first_time": float(times[active[0]]) if active.size else None,
        "last_time": float(times[active[-1]]) if active.size else None,
        "maximum_rows": int(count.max()),
        "terminal_rows": int(count[-1]),
        "terminal_height": float(dy * count[-1]),
        "row_counts_by_time": count.tolist(),
    }


def compare_height(times, reference, candidate, height):
    """Compute intersections exactly for piecewise-constant transverse row masks."""
    nr, nc = reference.shape[1], candidate.shape[1]
    edges = np.union1d(np.arange(nr + 1) * nc, np.arange(nc + 1) * nr)
    left = edges[:-1]
    weights = np.diff(edges) * (height / (nr * nc))
    reference_mask = reference[:, left // nc]
    candidate_mask = candidate[:, left // nr]
    intersection = np.sum((reference_mask & candidate_mask) * weights, axis=1)
    union = np.sum((reference_mask | candidate_mask) * weights, axis=1)
    integral_union = np.trapezoid(union, times)
    return {
        "terminal_y_intersection_over_union": float(intersection[-1] / union[-1]) if union[-1] else None,
        "space_time_y_intersection_over_union": (
            float(np.trapezoid(intersection, times) / integral_union) if integral_union else None
        ),
    }


def summarize(path, path_summary, times, masks, dy, reference_persistent):
    raw, resolved, spatial, persistent, branches = masks
    cfg = path_summary["config"]
    first = np.flatnonzero(persistent.any(axis=1))

    def branches_at(frame):
        return [{"row_index": int(row), "y_center": float((row + .5) * dy),
                 "branches": branches[frame, row]}
                for row in np.flatnonzero(persistent[frame])]

    return {
        "path": str(path),
        "trajectory_sha256": path_summary["trajectory_sha256"],
        "mesh_nx_ny": [cfg["nx"], cfg["ny"]],
        "family": path_summary["family"],
        "raw": track(times, raw, dy),
        "resolved_axial_lobes": track(times, resolved, dy),
        "transverse_support": track(times, spatial, dy),
        "persistent": track(times, persistent, dy),
        "first_persistent_confirmation_time": (
            float(times[first[0] + MIN_CONSECUTIVE_FRAMES - 1]) if first.size else None
        ),
        "persistent_row_indices_by_time": [np.flatnonzero(row).tolist() for row in persistent],
        "first_persistent_branches": branches_at(first[0]) if first.size else [],
        "terminal_persistent_branches": branches_at(len(times) - 1),
        **compare_height(times, reference_persistent, persistent, cfg["height"]),
    }


def audit(reference_path, candidate_paths):
    ref, times, fraction = load_run(reference_path)
    ref_cfg = ref["config"]
    ref_dy = ref_cfg["height"] / ref_cfg["ny"]
    ref_masks = diagnose(fraction, ref_cfg["width"] / ref_cfg["nx"], ref_dy)
    del fraction
    cases = [summarize(reference_path, ref, times, ref_masks, ref_dy, ref_masks[3])]
    for path in candidate_paths:
        run, candidate_times, fraction = load_run(path)
        cfg = run["config"]
        if cfg.keys() != ref_cfg.keys() or any(cfg[key] != ref_cfg[key] for key in cfg if key not in {"nx", "ny"}):
            raise ValueError(f"Only mesh dimensions may differ from the reference in {path}")
        if not np.array_equal(candidate_times, times):
            raise ValueError(f"Unsynchronized saved times in {path}")
        dy = cfg["height"] / cfg["ny"]
        masks = diagnose(fraction, cfg["width"] / cfg["nx"], dy)
        del fraction
        cases.append(summarize(path, run, times, masks, dy, ref_masks[3]))
    return {
        "reference": str(reference_path),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "times": times.tolist(),
        "criteria": {
            "tracer_level": LEVEL,
            "minimum_excursion_each_side": EXCURSION,
            "minimum_axial_width_per_lobe": MIN_BRANCH_WIDTH,
            "minimum_periodic_transverse_width": MIN_TRANSVERSE_WIDTH,
            "minimum_consecutive_saved_frames": MIN_CONSECUTIVE_FRAMES,
            "notes": ("Each high-to-low crossing needs both adjacent lobes to pass the width and excursion cutoffs. "
                      "The row must belong to a contiguous band of passing rows and belong to a passing band for "
                      "three successive saved frames at that same transverse row. All frames in qualifying windows "
                      "count, so first time is when the sequence begins. Row overlap uses exact interval intersection. "
                      "This is a contour morphology check. Row persistence alone does not identify a single "
                      "connected component or match branch positions in x.")
        },
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.reference, args.candidate)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    temporary.replace(args.output)
    for case in result["cases"]:
        raw, persistent = case["raw"], case["persistent"]
        print(f"{Path(case['path']).name:27s}  raw {raw['first_time']!s:>6s}, terminal {raw['terminal_rows']:3d}  "
              f"persistent {persistent['first_time']!s:>6s}, terminal {persistent['terminal_rows']:3d}  "
              f"space-time overlap {case['space_time_y_intersection_over_union']}")


if __name__ == "__main__":
    main()
