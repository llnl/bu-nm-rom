"""Score 4 by 1 rollouts on the common fine DG mesh and track tracer overturning."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from diagnostics import load_trajectory
from donors import write


LEVELS = (.35, .50, .65)
MIN_EXCURSION = .002
MIN_BRANCH_SPAN = 2 / 192


def fold_masks(y, dx, level):
    """Locate reverse crossings flanked by separated high and low tracer branches."""
    high = y >= level
    reverse = high[:, :-1] & ~high[:, 1:]
    raw = reverse.any(axis=1)
    robust = np.zeros(len(y), dtype=bool)
    cells = max(2, int(np.ceil(MIN_BRANCH_SPAN / dx - 1e-12)))
    for row_index in np.flatnonzero(raw):
        changes = np.flatnonzero(high[row_index, :-1] != high[row_index, 1:]) + 1
        row = y[row_index]
        for crossing_index, k in enumerate(changes):
            if not high[row_index, k - 1] or crossing_index in (0, len(changes) - 1):
                continue
            left, right = changes[crossing_index - 1], changes[crossing_index + 1]
            if k - left >= cells and right - k >= cells:
                if row[left:k].max() >= level + MIN_EXCURSION and row[k:right].min() <= level - MIN_EXCURSION:
                    robust[row_index] = True
                    break
    return raw, robust


def fields(q, dx, dy):
    rho = q[..., 0].astype(float)
    u, v = q[..., 1] / rho, q[..., 2] / rho
    fraction = q[..., 4] / rho
    vorticity = np.gradient(v, dx, axis=1) - (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2 * dy)
    return {"density": rho, "velocity": np.stack((u, v), axis=-1),
            "concentration": fraction, "vorticity": vorticity}


def overlap(source_size, target_size):
    """Average a piecewise constant field over target cells by exact interval overlap."""
    rows, columns, weights = [], [], []
    for target in range(target_size):
        left, right = target * source_size, (target + 1) * source_size
        for source in range(left // target_size, (right - 1) // target_size + 1):
            covered = min(right, (source + 1) * target_size) - max(left, source * target_size)
            rows.append(target)
            columns.append(source)
            weights.append(covered / source_size)
    return csr_matrix((weights, (rows, columns)), shape=(target_size, source_size))


def lift(a, ym, xm):
    ny, nx = a.shape[:2]
    if (ny, nx) == (ym.shape[0], xm.shape[0]):
        return a
    if ym.shape[0] % ny == xm.shape[0] % nx == 0:
        return a.repeat(ym.shape[0] // ny, axis=0).repeat(xm.shape[0] // nx, axis=1)
    refined = (ym @ a.reshape(ny, -1)).reshape(ym.shape[0], nx, *a.shape[2:])
    transposed = refined.swapaxes(0, 1)
    return (xm @ transposed.reshape(nx, -1)).reshape(xm.shape[0], ym.shape[0], *a.shape[2:]).swapaxes(0, 1)


def amp(y, dx, mode):
    coefficients = np.exp(-2j * np.pi * mode * (np.arange(len(y)) + .5) / len(y))
    return float(2 * abs((-dx * y.sum(axis=1)) @ coefficients) / len(y))


def track(times, raw, robust, reference_robust, ym):
    native_count = np.count_nonzero(raw, axis=1)
    supported = np.count_nonzero(robust, axis=1)
    target_support = np.count_nonzero(reference_robust, axis=1)
    on_fine = (ym @ robust.astype(float).T).T
    intersection = np.sum(on_fine * reference_robust, axis=1)
    union = np.sum(on_fine, axis=1) + target_support - intersection
    any_raw = np.flatnonzero(native_count)
    any_robust = np.flatnonzero(supported)
    return {
        "first_fold_time": float(times[any_raw[0]]) if any_raw.size else None,
        "first_supported_fold_time": float(times[any_robust[0]]) if any_robust.size else None,
        "terminal_fold_rows": int(native_count[-1]),
        "terminal_supported_fold_rows": int(supported[-1]),
        "terminal_reference_supported_rows": int(target_support[-1]),
        "terminal_supported_row_iou": float(intersection[-1] / union[-1]) if union[-1] else None,
        "space_time_supported_row_iou": float(np.trapezoid(intersection, times) / np.trapezoid(union, times))
        if np.any(union) else None,
        "raw_rows_by_time": native_count.tolist(),
        "supported_rows_by_time": supported.tolist(),
        "supported_height_by_time": (supported / raw.shape[1]).tolist(),
    }


def score(candidate, reference):
    candidate, reference = Path(candidate), Path(reference)
    ref, times, qr = load_trajectory(reference)
    if candidate.resolve() == reference.resolve():
        run, candidate_times, qa = ref, times, qr
    else:
        run, candidate_times, qa = load_trajectory(candidate)
    cfg, ref_cfg = run["config"], ref["config"]
    if {key: value for key, value in cfg.items() if key not in {"nx", "ny"}} != {
            key: value for key, value in ref_cfg.items() if key not in {"nx", "ny"}}:
        raise ValueError("Only resolution may differ from the fine run")
    if not np.array_equal(times, candidate_times):
        raise ValueError("Compare synchronized samples")
    nx, ny, nxf, nyf = cfg["nx"], cfg["ny"], ref_cfg["nx"], ref_cfg["ny"]
    ym, xm = overlap(ny, nyf), overlap(nx, nxf)
    dx, dy = cfg["width"] / nx, cfg["height"] / ny
    dxf, dyf = cfg["width"] / nxf, cfg["height"] / nyf
    names = ("density", "velocity", "concentration", "vorticity", "interface_amplitude", "mixing_layer_concentration")
    numerator = {name: [] for name in names}
    denominator = {name: [] for name in names}
    contours = {level: [[], [], []] for level in LEVELS}
    for q, r in zip(qa, qr, strict=True):
        a, b = fields(q, dx, dy), fields(r, dxf, dyf)
        for name, reference_field in b.items():
            delta = lift(a[name], ym, xm) - reference_field
            numerator[name].append(np.sum(delta**2))
            denominator[name].append(np.sum(reference_field**2))
            if name == "concentration":
                mask = (reference_field >= .05) & (reference_field <= .95)
                numerator["mixing_layer_concentration"].append(np.sum(delta[mask]**2))
                denominator["mixing_layer_concentration"].append(np.sum(reference_field[mask]**2))
        ma, mb = amp(a["concentration"], dx, cfg["mode"]), amp(b["concentration"], dxf, cfg["mode"])
        numerator["interface_amplitude"].append((ma - mb)**2)
        denominator["interface_amplitude"].append(mb**2)
        for level, (raw, supported, reference_supported) in contours.items():
            m, s = fold_masks(a["concentration"], dx, level)
            raw.append(m)
            supported.append(s)
            reference_supported.append(fold_masks(b["concentration"], dxf, level)[1])
    errors = {name: float(100 * np.sqrt(np.trapezoid(numerator[name], times) /
                                        np.trapezoid(denominator[name], times))) for name in names}
    return {
        "candidate": str(candidate), "reference": str(reference), "nx": nx, "ny": ny,
        "family": run["family"], "tile": run.get("patch_cells"), "learned_rank": run.get("learned_rank"),
        "analytic_rank": run.get("analytic_rank"), "coordinates_per_tile": run.get("coordinates_per_tile"),
        "autoencoder_converged": run.get("autoencoder_converged"),
        "online_seconds": run["wall_seconds"], "fine_online_seconds": ref["wall_seconds"],
        "speedup": ref["wall_seconds"] / run["wall_seconds"],
        "error_percent": errors, "times": times.tolist(),
        "folds": {f"{level:.2f}": track(times, *map(np.asarray, data), ym) for level, data in contours.items()},
        "metrics": {"space_time": "Relative trapezoidal L2, all fields compared on the fine mesh.",
                    "lift": "Area-average the piecewise-constant candidate field over each fine cell.",
                    "vorticity": "Centered native-grid velocity derivatives before lift; periodic in y.",
                    "mixing_layer_concentration": "Score where reference heavy fraction is in [0.05, 0.95].",
                    "supported_fold": "A reverse crossing bracketed by two other crossings with sufficient branch spans and tracer excursions.",
                    "min_branch_span": MIN_BRANCH_SPAN, "min_tracer_excursion": MIN_EXCURSION},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write(args.output, score(args.candidate, args.reference))


if __name__ == "__main__":
    main()
