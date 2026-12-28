"""Material-interface diagnostics for the single-mode planar RMI benchmark."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq


def planar_prediction(config, frame_speed=0.):
    """Normal shock and exact 1D Riemann states at the unperturbed interface."""
    gamma, mach, p0 = config["gamma"], config["mach"], config["pressure"]
    rho_left, rho_right = config["density_left"], config["density_right"]
    incident = mach * np.sqrt(gamma * p0 / rho_left)
    compression = (gamma + 1.) * mach**2 / ((gamma - 1.) * mach**2 + 2.)
    rho2 = rho_left * compression
    u2 = incident * (1. - 1. / compression)
    p2 = p0 * (1. + 2. * gamma / (gamma + 1.) * (mach**2 - 1.))

    def wave_velocity(p, rho, base):
        if p > base:
            return (p - base) * np.sqrt((2. / ((gamma + 1.) * rho)) /
                                        (p + (gamma - 1.) / (gamma + 1.) * base))
        c = np.sqrt(gamma * base / rho)
        return 2. * c / (gamma - 1.) * ((p / base)**((gamma - 1.) / (2. * gamma)) - 1.)

    def velocity_mismatch(p):
        return wave_velocity(p, rho2, p2) + wave_velocity(p, rho_right, p0) - u2

    hi = max(p0, p2)
    while velocity_mismatch(hi) < 0.:
        hi *= 2.
    star_p = brentq(velocity_mismatch, min(p0, p2) * 1.e-7, hi)
    star_u = .5 * (u2 + wave_velocity(star_p, rho_right, p0) - wave_velocity(star_p, rho2, p2))

    def star_density(rho, pressure):
        ratio = star_p / pressure
        if ratio <= 1.:
            return rho * ratio**(1. / gamma)
        weight = (gamma - 1.) / (gamma + 1.)
        return rho * (ratio + weight) / (weight * ratio + 1.)

    left_star, right_star = star_density(rho2, p2), star_density(rho_right, p0)
    atwood = (right_star - left_star) / (right_star + left_star)
    impact = (config["interface_x"] - config["shock_x"]) / incident
    compressed = config["amplitude"] * (1. - star_u / incident)
    wave_number = 2. * np.pi * config["mode"] / config["height"]
    return {"incident_shock_speed": incident - frame_speed, "impact_time": impact,
            "contact_speed": star_u - frame_speed, "frame_speed": frame_speed,
            "transmitted_shock_speed": np.sqrt(gamma * p0 / rho_right) * np.sqrt(
                (gamma + 1.) / (2. * gamma) * star_p / p0 + (gamma - 1.) / (2. * gamma)) - frame_speed,
            "postshock_atwood": atwood, "star_pressure": star_p,
            "impulsive_amplitude_slope_estimate": wave_number * atwood * compressed * star_u}


def load_trajectory(directory):
    record = json.loads((directory / "summary.json").read_text())
    config = record["config"]
    with np.load(directory / "trajectory.npz", allow_pickle=False) as pack:
        times, states = pack["times"], pack["states"]
    if (states.shape != (len(times), config["ny"], config["nx"], 5)
            or not np.isfinite(states).all() or not np.all(np.diff(times) > 0.)):
        raise ValueError(f"Invalid trajectory in {directory}")
    if not np.allclose([times[0], times[-1]], [0., config["final_time"]], atol=1.e-12, rtol=0.):
        raise ValueError(f"Incomplete trajectory in {directory}")
    return record, times, states


def material_history(states, width, mode):
    """Track interface modes from the half-tracer contour and row integrals."""
    if np.min(states[..., 0]) <= 0:
        raise ValueError("Mass fraction requires positive density")
    tracer = states[..., 4] / states[..., 0]
    dx = width / tracer.shape[-1]
    x = dx * (np.arange(tracer.shape[-1]) + .5)
    marker = np.exp(-2j * np.pi * mode * (np.arange(tracer.shape[1]) + .5) / tracer.shape[1])
    volume_center = width - dx * np.sum(tracer, axis=-1)
    crossing = np.empty_like(volume_center)
    multiplicity = np.zeros_like(volume_center, dtype=int)
    for t, frame in enumerate(tracer):
        for y, row in enumerate(frame):
            hits = np.flatnonzero((row[:-1] < .5) & (row[1:] >= .5))
            multiplicity[t, y] = len(hits)
            if not len(hits):
                crossing[t, y] = np.nan
                continue
            xs = x[hits] + dx * (.5 - row[hits]) / (row[hits + 1] - row[hits])
            crossing[t, y] = xs[np.argmin(np.abs(xs - volume_center[t, y]))]
    coefficient = 2. * (volume_center @ marker) / len(marker)
    contour_coefficient = 2. * (crossing @ marker) / len(marker)
    return {"mode_amplitude_volume": np.abs(coefficient), "mode_phase_volume": np.angle(coefficient),
            "mode_amplitude_contour": np.abs(contour_coefficient),
            "mean_interface_position": volume_center.mean(axis=1),
            "mixed_width": dx * np.sum(4. * tracer * (1. - tracer), axis=(1, 2)) / tracer.shape[1],
            "single_crossing_fraction": np.mean(multiplicity == 1, axis=1),
            "tracer_min": float(tracer.min()), "tracer_max": float(tracer.max())}


def fit_slope(times, values, start, stop):
    keep = (times >= start) & (times <= stop) & np.isfinite(values)
    if keep.sum() < 4:
        raise ValueError("At least four finite samples are needed in the growth window")
    selected = values[keep]
    slope, intercept = np.polyfit(times[keep], selected, 1)
    residual = selected - (slope * times[keep] + intercept)
    return {"slope": float(slope), "intercept": float(intercept), "samples": int(keep.sum()),
            "r_squared": float(1. - residual @ residual / np.sum((selected - selected.mean())**2))}


def early_report(config, times, history, frame_speed=0.):
    planar = planar_prediction(config, frame_speed)
    impact = planar["impact_time"]
    windows = ((impact + .16, impact + .66), (impact + .21, impact + .76), (impact + .27, impact + .87))
    return {"planar_1d": planar, "growth_windows": [
        {"start": a, "stop": b,
         "contour": fit_slope(times, history["mode_amplitude_contour"], a, b),
         "row_integral": fit_slope(times, history["mode_amplitude_volume"], a, b),
         "contact": fit_slope(times, history["mean_interface_position"], a, b),
         "minimum_single_crossing_fraction": float(history["single_crossing_fraction"][
             (times >= a) & (times <= b)].min())}
        for a, b in windows],
        "terminal_contour_single_crossing_fraction": float(history["single_crossing_fraction"][-1]),
        "terminal_mixed_width": float(history["mixed_width"][-1])}


def relative_space_time(times, value, reference):
    a = (value - reference).reshape(len(times), -1)
    b = reference.reshape(len(times), -1)
    return float(np.sqrt(np.trapezoid(np.einsum("ij,ij->i", a, a, dtype=float), times)
                         / np.trapezoid(np.einsum("ij,ij->i", b, b, dtype=float), times)))


def restrict_conserved(fine, shape):
    _, ny, nx, _ = fine.shape
    ty, tx = shape
    if ny % ty or nx % tx:
        raise ValueError("Score with nested meshes or a conservative overlap operator")
    return fine.reshape(len(fine), ty, ny // ty, tx, nx // tx, 5).mean(axis=(2, 4), dtype=float)


def compare(a_dir, b_dir):
    a, times, q = load_trajectory(a_dir)
    b, bt, r = load_trajectory(b_dir)
    if not np.allclose(times, bt, atol=2.e-12, rtol=0.):
        raise ValueError("Reference and candidate must share output times")
    for key in ("width", "height", "mode", "mach", "shock_x", "interface_x", "amplitude", "phase",
                "density_left", "density_right", "pressure", "gamma"):
        if a["config"][key] != b["config"][key]:
            raise ValueError(f"Reference and candidate differ in {key}")
    frame_speed = a.get("frame_speed", 0.)
    if b.get("frame_speed", 0.) != frame_speed:
        raise ValueError("Reference and candidate must use the same inertial frame")
    cfg = a["config"]
    hist_a = material_history(q, cfg["width"], cfg["mode"])
    hist_b = material_history(r, cfg["width"], cfg["mode"])
    r_on_a = restrict_conserved(r, q.shape[1:3])
    qa, qb = q.astype(float), r_on_a
    metrics = {"density": relative_space_time(times, qa[..., 0], qb[..., 0]),
               "velocity": relative_space_time(times, qa[..., 1:3] / qa[..., :1], qb[..., 1:3] / qb[..., :1]),
               "concentration": relative_space_time(times, qa[..., 4] / qa[..., 0], qb[..., 4] / qb[..., 0]),
               "interface_amplitude": relative_space_time(times, hist_a["mode_amplitude_volume"],
                                                           hist_b["mode_amplitude_volume"]),
               "interface_travel": float(abs(hist_a["mean_interface_position"][-1] -
                                             hist_b["mean_interface_position"][-1]))}
    return {"candidate": str(a_dir), "reference": str(b_dir),
            "candidate_growth": early_report(cfg, times, hist_a, frame_speed),
            "reference_growth": early_report(b["config"], times, hist_b, frame_speed), "relative_space_time": metrics}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--candidate", type=Path, required=True)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    result = compare(args.candidate, args.reference)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, indent=2))
