"""Conservative tiled POD and autoencoder projection for the native Euler DG update."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

if __package__:
    from . import fom
else:
    import fom


FIELDS = 5
FLOOR = 1e-10
ROUND_OFF = 128 * np.finfo(float).eps


def _rational(values):
    return 0.5 * (values + values / (1.0 + values * values))


@dataclass
class PatchModel:
    """Constant tile means plus scaled orthonormal modes and an optional AE residual."""

    tile: int
    basis: np.ndarray
    scale: np.ndarray
    complement: np.ndarray | None = None
    W_in: np.ndarray | None = None
    b_in: np.ndarray | None = None
    W_out: np.ndarray | None = None

    def __post_init__(self):
        if not isinstance(self.tile, (int, np.integer)) or self.tile < 2:
            raise ValueError("Patch size must be an integer of at least two cells per side")
        self.basis = self._check_modes(self.basis)
        self.scale = np.asarray(self.scale, dtype=float)
        if self.scale.shape != (FIELDS,) or not np.isfinite(self.scale).all() or np.any(self.scale <= 0):
            raise ValueError("A positive finite scale is required for each conserved field")
        weights = (self.complement, self.W_in, self.b_in, self.W_out)
        if all(value is None for value in weights):
            return
        if any(value is None for value in weights):
            raise ValueError("The autoencoder requires every residual decoder array")
        self.complement = self._check_modes(self.complement)
        self.W_in, self.b_in, self.W_out = map(np.asarray, (self.W_in, self.b_in, self.W_out))
        hidden = self.b_in.size
        if (self.b_in.shape != (hidden,) or hidden == 0
                or self.W_in.shape != (len(self.basis), hidden)
                or self.W_out.shape != (hidden, len(self.complement))
                or not all(np.isfinite(value).all() for value in (self.W_in, self.b_in, self.W_out))):
            raise ValueError("Invalid residual decoder weight shapes or values")
        if not np.allclose(self.basis @ self.complement.T, 0.0, rtol=0.0, atol=1e-10):
            raise ValueError("The decoder residual must be orthogonal to the fixed encoder")
        self._hidden_at_zero = _rational(self.b_in)

    def _check_modes(self, modes):
        modes = np.asarray(modes, dtype=float)
        dimension = self.tile * self.tile * FIELDS
        if (modes.ndim != 2 or modes.shape[1] != dimension or not len(modes)
                or not np.isfinite(modes).all()
                or not np.allclose(modes @ modes.T, np.eye(len(modes)), rtol=0.0, atol=1e-10)
                or not np.allclose(modes.reshape(len(modes), -1, FIELDS).mean(axis=1), 0.0,
                                   rtol=0.0, atol=1e-10)):
            raise ValueError("Expected an orthonormal basis of zero-mean patch modes")
        return np.ascontiguousarray(modes)

    @classmethod
    def from_checkpoint(cls, path, family="pod"):
        if family not in ("pod", "autoencoder"):
            raise ValueError("Expected 'pod' or 'autoencoder'")
        with np.load(path, allow_pickle=False) as checkpoint:
            common = (int(checkpoint["tile"].item()), checkpoint["basis"], checkpoint["scale"])
            if family == "pod":
                return cls(*common)
            return cls(*common, *(checkpoint[name] for name in ("complement", "W_in", "b_in", "W_out")))

    @property
    def coordinates(self):
        return FIELDS + len(self.basis)

    @property
    def family(self):
        return "autoencoder" if self.complement is not None else "pod"

    def split(self, state):
        ny, nx, fields = state.shape
        p = self.tile
        if ny % p or nx % p or fields != FIELDS:
            raise ValueError("Both mesh dimensions must be divisible by the patch size")
        return state.reshape(ny // p, p, nx // p, p, FIELDS).transpose(0, 2, 1, 3, 4).reshape(-1, p * p, FIELDS)

    def assemble(self, patches, ny, nx):
        p = self.tile
        return patches.reshape(ny // p, nx // p, p, p, FIELDS).transpose(0, 2, 1, 3, 4).reshape(ny, nx, FIELDS)

    def project(self, patches):
        means = patches.mean(axis=1)
        centered = (patches - means[:, None, :]) / self.scale
        return means, centered.reshape(len(patches), -1) @ self.basis.T

    def reconstruct(self, means, z):
        centered = z @ self.basis
        if self.complement is not None:
            hidden = _rational(z @ self.W_in + self.b_in) - self._hidden_at_zero
            centered += (hidden @ self.W_out) @ self.complement
        return means[:, None, :] + centered.reshape(len(z), -1, FIELDS) * self.scale


def _pressure(state, gamma):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (gamma - 1.0) * (state[..., 3] - 0.5 * np.sum(state[..., 1:3] ** 2, axis=-1) / state[..., 0])


class StageMeanError(FloatingPointError):
    """A positivity repair preserving a patch's conservative mean is unavailable."""


def limit_patches(patches, means, gamma):
    """Repair invalid values by contracting gradients around admissible tile means."""
    if not np.isfinite(patches).all() or not np.isfinite(means).all():
        raise StageMeanError("A reduced stage produced a nonfinite state")
    slack = ROUND_OFF * np.maximum(1.0, means[:, 0])
    if (np.any(means[:, 0] <= FLOOR) or np.any(_pressure(means, gamma) <= FLOOR)
            or np.any(means[:, 4] < -slack) or np.any(means[:, 4] - means[:, 0] > slack)):
        raise StageMeanError("A reduced stage produced an inadmissible conservative patch mean")

    gas_bad = (np.min(patches[..., 0], axis=1) < FLOOR) | (np.min(_pressure(patches, gamma), axis=1) < FLOOR)
    if np.any(gas_bad):
        gas = patches[gas_bad, :, :4]
        anchor = means[gas_bad, None, :4]
        contrast = gas - anchor
        # The density constraint gives a closed upper bound. The pressure
        # constraint is convex along each segment from the same patch mean.
        minimum = np.min(gas[..., 0], axis=1)
        high = np.ones(len(gas))
        rho_bad = minimum < FLOOR
        high[rho_bad] = (anchor[rho_bad, 0, 0] - FLOOR) / (anchor[rho_bad, 0, 0] - minimum[rho_bad])
        high *= 1.0 - ROUND_OFF
        pressure_bad = np.min(_pressure(anchor + high[:, None, None] * contrast, gamma), axis=1) < FLOOR
        if np.any(pressure_bad):
            base, delta = anchor[pressure_bad], contrast[pressure_bad]
            upper = high[pressure_bad]
            lower = np.zeros_like(upper)
            for _ in range(34):
                mid = 0.5 * (lower + upper)
                admissible = np.min(_pressure(base + mid[:, None, None] * delta, gamma), axis=1) >= FLOOR
                lower = np.where(admissible, mid, lower)
                upper = np.where(admissible, upper, mid)
            high[pressure_bad] = lower
        patches[gas_bad, :, :4] = anchor + high[:, None, None] * contrast

    density, tracer = patches[..., 0], patches[..., 4]
    tracer_bad = np.any((tracer < -slack[:, None]) | (tracer > density + slack[:, None]), axis=1)
    if np.any(tracer_bad):
        rho = density[tracer_bad]
        # This affine anchor has the right tracer mean even in a tile with
        # a spatially varying density and a pure-species mean fraction.
        fraction = means[tracer_bad, 4] / means[tracer_bad, 0]
        base = fraction[:, None] * rho
        delta = tracer[tracer_bad] - base
        below = np.divide(-base, delta, out=np.ones_like(delta), where=delta < 0)
        above = np.divide(rho - base, delta, out=np.ones_like(delta), where=delta > 0)
        theta = np.clip(np.min(np.minimum(below, above), axis=1), 0.0, 1.0)
        patches[tracer_bad, :, 4] = base + ((1.0 - ROUND_OFF) * theta[:, None]) * delta

    if (np.min(patches[..., 0]) <= 0.0 or np.min(_pressure(patches, gamma)) <= 0.0
            or np.any(patches[..., 4] < -slack[:, None])
            or np.any(patches[..., 4] > patches[..., 0] + slack[:, None])):
        raise StageMeanError("The conservative positivity guard did not produce an admissible stage")
    return int(np.count_nonzero(gas_bad)), int(np.count_nonzero(tracer_bad))


def solve(cfg, model, initial_state=None, steps=None):
    """Advance frozen tile coordinates with one shared native residual per SSPRK stage."""
    start = perf_counter()
    initial_state = fom.initial(cfg) if initial_state is None else np.asarray(initial_state, dtype=float)
    if initial_state.shape != (cfg.ny, cfg.nx, FIELDS):
        raise ValueError("Initial state does not match the configured mesh")
    if cfg.frames < 2 or cfg.final_time <= 0:
        raise ValueError("At least two output frames and positive final time are required")

    def decode(means, z):
        patches = model.reconstruct(means, z)
        counts = limit_patches(patches, means, cfg.gamma)
        if any(counts):
            # Rebase the fixed encoder on the actual guarded reconstruction.
            _, z = model.project(patches)
        return model.assemble(patches, cfg.ny, cfg.nx), z, counts

    cell_area = cfg.width * cfg.height / (cfg.nx * cfg.ny)
    initial_total = initial_state.sum(axis=(0, 1)) * cell_area
    means, z = model.project(model.split(initial_state))
    state, z, counts = decode(means, z)
    net = np.zeros(FIELDS)
    times = np.linspace(0.0, cfg.final_time, cfg.frames)
    saved, budgets, time_steps = [state], [state.sum(axis=(0, 1)) * cell_area - initial_total], []
    replay = None if steps is None else np.asarray(steps, dtype=float)
    if replay is not None and (replay.ndim != 1 or not len(replay)
                               or not np.isfinite(replay).all() or np.any(replay <= 0.0)):
        raise ValueError("A fixed step replay must be a vector of positive durations")
    gas_events, tracer_events = counts
    retries = 0
    t = 0.0
    tolerance = ROUND_OFF * max(1.0, cfg.final_time)

    for target in times[1:]:
        while target - t > tolerance:
            remaining = target - t
            if replay is None:
                dt = min(fom.time_step(state, cfg), remaining)
            else:
                if len(time_steps) >= len(replay):
                    raise ValueError("Fixed step replay ended before the final output")
                dt = replay[len(time_steps)]
                if dt > remaining + tolerance:
                    raise ValueError("Fixed step replay skipped a scheduled output")
            if not np.isfinite(dt) or dt <= 0.0 or t + dt == t:
                raise FloatingPointError("The reduced CFL estimate failed to advance time")

            rate, flux = fom.rhs(state, cfg)
            mean_rate, z_rate = model.project(model.split(rate))
            for attempt in range(13):
                try:
                    mid_means = means + dt * mean_rate
                    mid, mid_z, first_counts = decode(mid_means, z + dt * z_rate)
                    mid_rate, mid_flux = fom.rhs(mid, cfg)
                    second_mean_rate, second_z_rate = model.project(model.split(mid_rate))
                    next_means = means + 0.5 * dt * (mean_rate + second_mean_rate)
                    next_z = 0.5 * (z + mid_z + dt * second_z_rate)
                    next_state, next_z, second_counts = decode(next_means, next_z)
                except StageMeanError:
                    if replay is not None or attempt == 12:
                        raise
                    dt *= 0.5
                    retries += 1
                    continue
                break
            state, means, z = next_state, next_means, next_z
            net += 0.5 * dt * (flux + mid_flux)
            gas_events += first_counts[0] + second_counts[0]
            tracer_events += first_counts[1] + second_counts[1]
            time_steps.append(dt)
            t += dt
        t = target
        saved.append(state)
        budgets.append(state.sum(axis=(0, 1)) * cell_area - initial_total - net)

    if replay is not None and len(time_steps) != len(replay):
        raise ValueError("Fixed step replay contains unused steps")
    elapsed = perf_counter() - start
    states = np.stack(saved)
    concentration = states[..., 4] / states[..., 0]
    return {
        "times": times, "states": states, "conservation_residual": np.stack(budgets),
        "tile": model.tile, "family": model.family,
        "coordinates_per_tile": model.coordinates, "wall_seconds": elapsed,
        "step_count": len(time_steps), "time_steps": np.asarray(time_steps),
        "time_step_min": min(time_steps), "time_step_max": max(time_steps),
        "positivity_limited_tile_events": gas_events, "tracer_limited_tile_events": tracer_events,
        "step_retries": retries, "min_density": float(np.min(states[..., 0])),
        "min_pressure": float(np.min(_pressure(states, cfg.gamma))),
        "min_mass_fraction": float(np.min(concentration)), "max_mass_fraction": float(np.max(concentration)),
    }
