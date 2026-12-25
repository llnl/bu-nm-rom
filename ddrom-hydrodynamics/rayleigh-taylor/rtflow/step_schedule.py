"""Piecewise-constant saved-frame schedules with variable-step IMEX-BDF2."""

from operator import index
from time import perf_counter

import numpy as np

from .dd import CondensedStep


def compile_schedule(final_time, save_dt, stages):
    if not np.isfinite(final_time) or not np.isfinite(save_dt) or min(final_time, save_dt) <= 0:
        raise ValueError("The horizon and saved output interval must be positive and finite")
    n_save = round(final_time / save_dt)
    if n_save < 1 or not np.isclose(n_save * save_dt, final_time, rtol=1e-12, atol=1e-14):
        raise ValueError("The horizon must contain a whole number of saved output intervals")
    interval_counts = []
    start_frame = 0
    for end_frame, count in stages:
        end_frame, count = index(end_frame), index(count)
        if not start_frame < end_frame <= n_save or count < 1:
            raise ValueError("Schedule endpoints must increase and the substep counts must be positive")
        interval_counts.extend([count] * (end_frame - start_frame))
        start_frame = end_frame
    if start_frame != n_save:
        raise ValueError("The schedule must end at the final saved frame")

    steps = []
    for frame, count in enumerate(interval_counts, start=1):
        steps.extend((count, None) for _ in range(count - 1))
        steps.append((count, frame))
    return steps


def march_schedule(model, final_time, save_dt, stages, initial):
    """Advance the same DD model with stage endpoints on the saved output grid.

    A stage is (end_frame, steps_per_saved_interval), with the first
    output at frame zero. For ratio r=h/h_previous, the normalized BDF2
    derivative weights are ((1+2r)/(1+r), -(1+r), r*r/(1+r)), and the
    explicit terms are extrapolated with weights (1+r, -r). Only the
    very first update is Euler. The affine lift stays at the initial state.
    """
    steps = compile_schedule(final_time, save_dt, stages)
    u0, c0 = (np.asarray(f, dtype=float) for f in initial)
    if (u0.shape != (model.n_u,) or c0.shape != (model.n_c,)
            or not np.isfinite(u0).all() or not np.isfinite(c0).all()):
        raise ValueError("Initial fields do not match the global assembled mesh")

    start = perf_counter()
    fem = model.fem
    initial_diffusion = model.project(fem.nu * (fem.Ku @ u0), fem.kappa * (fem.Kc @ c0))
    first_count = steps[0][0]
    first = CondensedStep(model, 1. / (save_dt / first_count))
    factors = {}
    updates = []
    for (previous_count, _), (count, _) in zip(steps, steps[1:]):
        key = previous_count, count
        if key not in factors:
            h = save_dt / count
            ratio = previous_count / count
            leading = (1. + 2. * ratio) / (1. + ratio)
            factors[key] = (CondensedStep(model, leading / h), h, 1. + ratio,
                            ratio * ratio / (1. + ratio), ratio)
        updates.append(factors[key])
    model.setup_seconds = model.assembly_seconds + (perf_counter() - start)
    model.schedule_metadata = {
        "advance_count": len(steps),
        "factor_count": 1 + len(factors),
        "unique_bdf_step_count_pairs": [list(key) for key in factors],
        "min_step": min(save_dt / count for count, _ in steps),
        "max_step": max(save_dt / count for count, _ in steps),
    }

    start = perf_counter()
    yield 0., u0, c0, np.zeros(len(model.p_nodes))
    previous_load = model._load(u0, c0)
    state, pressure = first.solve(-initial_diffusion - previous_load)
    previous_state = np.zeros_like(state)
    weights = fem.pressure_weights[model.p_nodes]
    for step, (_, frame) in enumerate(steps, start=1):
        u, c = model.decode(state)
        u, c = u + u0, c + c0
        if not np.isfinite(u).all() or not np.isfinite(c).all():
            raise FloatingPointError(f"Nonfinite reduced state at scheduled step {step}")
        if frame is not None:
            pressure = pressure - weights @ pressure / weights.sum()
            yield frame * save_dt, u, c, pressure
        if step < len(steps):
            advance, h, current_weight, old_weight, ratio = updates[step - 1]
            load = model._load(u, c)
            history = model.mass_action(current_weight * state - old_weight * previous_state) / h
            previous_state = state
            state, pressure = advance.solve(history - initial_diffusion - current_weight * load
                                            + ratio * previous_load)
            previous_load = load
    model.online_seconds = perf_counter() - start
