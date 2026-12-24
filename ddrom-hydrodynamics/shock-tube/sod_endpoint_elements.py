"""Conservative adapters for off-grid patch sizes and coarse temporal meshes."""

import numpy as np
from numba import njit

from continuous_elements import (
    BatchedDG0, BatchedLinearDG, ContinuousGate, ContinuousPOD,
    contract_gate_faces, fine_steps, hancock_update, modal_steps,
)
from pareto_elements import CommonOutput
from sod_elements import check_saved_cell, gate_profile, rollout, save_cell_averages


@njit(cache=True)
def remap_cell_averages(values, count):
    """Integrate a piecewise-constant field over another uniform partition."""
    cells = len(values)
    result = np.zeros((count, 3))
    for j in range(count):
        start = j * cells
        stop = start + cells
        for i in range(start // count, (stop - 1) // count + 1):
            weight = (min(stop, (i + 1) * count) - max(start, i * count)) / cells
            for k in range(3):
                result[j, k] += weight * values[i, k]
    return result


class ConservativeOutput:
    def __init__(self, model, cells):
        self.model = model
        self.cells = cells
        self.rhs = model.rhs
        if hasattr(model, "advance"):
            self.advance = model.advance
        if hasattr(model, "limit"):
            self.limit = model.limit

    def encode(self, q):
        return self.model.encode(remap_cell_averages(q, self.model.cells))

    def decode(self, z):
        return remap_cell_averages(self.model.decode(z), self.cells)


def common_output(model, cells):
    if cells % model.cells == 0:
        return CommonOutput(model, cells)
    return ConservativeOutput(model, cells)


@njit(cache=True)
def dg0_bins(z):
    return z


@njit(cache=True)
def modal_bins(z, shape):
    return (z[0, :, None, :] + shape.reshape(1, -1, 1) * z[1, :, None, :]).reshape(-1, 3)


@njit(cache=True)
def store_native_bins(profile, target):
    """Store the decoded native cells in patch order and validate each state."""
    for patch in range(len(profile)):
        for j in range(profile.shape[1]):
            rho, momentum, energy = profile[patch, j]
            check_saved_cell(rho, momentum, energy)
            i = patch * profile.shape[1] + j
            target[i, 0], target[i, 1], target[i, 2] = rho, momentum, energy


@njit(cache=True)
def nested_means(field, count):
    """Restrict conserved averages from a nested uniform grid in one pass."""
    width, remainder = divmod(len(field), count)
    if not width or remainder:
        raise ValueError("Native cells must tile the input grid")
    means = np.empty((count, 3))
    for i in range(count):
        rho = momentum = energy = 0.0
        for j in range(i * width, (i + 1) * width):
            rho += field[j, 0]
            momentum += field[j, 1]
            energy += field[j, 2]
        means[i, 0], means[i, 1], means[i, 2] = rho / width, momentum / width, energy / width
    return means


@njit(cache=True)
def record_gate_means(initial, steps, dt, args, threshold, contact, activation,
                      trace_fraction, material_fraction):
    """For one output bin the exact conservative decoder integral is the mean."""
    z = initial.copy()
    states = np.empty((steps + 1, len(z), 3))
    loads = np.zeros((steps + 1, 3))
    store_native_bins(z.reshape(-1, 1, 3), states[0])
    for i in range(steps):
        faces = gate_profile(z, *args, True, threshold, contact, activation, True)
        contract_gate_faces(faces, z, trace_fraction, material_fraction)
        loads[i + 1] = loads[i] + dt * hancock_update(z, faces, dt * len(z), contact)
        store_native_bins(z.reshape(-1, 1, 3), states[i + 1])
    return states, loads


@njit(cache=True)
def record_gate_endpoints(z, steps, dt, initial, args, threshold, contact, activation,
                          trace_fraction, material_fraction):
    """Reuse each full spatial decode for both the saved field and the Hancock faces."""
    fields = np.empty((steps + 1, len(initial), 3))
    loads = np.zeros((steps + 1, 3))
    for i in range(steps + 1):
        profile = gate_profile(z, *args, False, threshold, contact, activation, True)
        store_native_bins(profile[:, 1:-1, :], fields[i])
        if i < steps:
            # The two face planes can be updated in place after storing the interior.
            ends = profile[:, ::profile.shape[1] - 1, :]
            contract_gate_faces(ends, z, trace_fraction, material_fraction)
            loads[i + 1] = loads[i] + dt * hancock_update(z, ends, dt * len(z), contact)
    return fields, loads


@njit(cache=True)
def record_endpoints(z, steps, dt, initial, step, step_args, decode, decode_args):
    fields = np.empty((steps + 1, len(initial), 3))
    loads = np.zeros((steps + 1, 3))
    for i in range(steps + 1):
        values = decode(z, *decode_args)
        store_native_bins(values.reshape(-1, 1, 3), fields[i])
        if i < steps:
            z, load = step(z, 1, dt, *step_args)
            loads[i + 1] = loads[i] + load
    return fields, loads


@njit(cache=True)
def interpolate_outputs(states, loads, initial, cells, frames):
    """Interpolate conserved averages and loads at identical times, then expand bins."""
    steps = len(states) - 1
    saved = np.empty((frames, cells, 3))
    balance = np.empty((frames, 3))
    for frame in range(frames):
        i, rem = divmod(frame * steps, frames - 1)
        field, load = states[i], loads[i]
        if rem:
            a = rem / (frames - 1)
            load = load + a * (loads[i + 1] - load)
            balance[frame] = save_cell_averages(field, initial, load, saved[frame], states[i + 1], a)
        else:
            balance[frame] = save_cell_averages(field, initial, load, saved[frame])
    return saved, balance


def endpoint_rollout(model, initial, steps, frames, end):
    if initial.shape != (model.cells, 3) or steps < 1 or frames < 2:
        raise ValueError("Incompatible initial state or output schedule")
    if not isinstance(model, CommonOutput) or steps > frames - 1:
        return rollout(model, initial, steps, frames, end)
    native = model.model
    # Gate subclasses with subgroup coordinates use different updates.
    if type(native) is ContinuousGate:
        material = native.trace_fraction if native.material_fraction is None else native.material_fraction
        native_initial = nested_means(initial, native.cells)
        if native.size == 1:
            states, loads = record_gate_means(
                native_initial, steps, end / steps, native.args, native.threshold,
                native.contact, native.activation, native.trace_fraction, material,
            )
        else:
            states, loads = record_gate_endpoints(
                nested_means(native_initial, native.cells // native.size),
                steps, end / steps, native_initial, native.args, native.threshold,
                native.contact, native.activation, native.trace_fraction, material,
            )
        fields, balance = interpolate_outputs(states, loads, native_initial, len(initial), frames)
        return np.linspace(0, end, frames), fields, balance
    elif type(native) is BatchedDG0:
        step, step_args = fine_steps, (native.cells, native.contact)
        decode, decode_args = dg0_bins, ()
    elif type(native) in (BatchedLinearDG, ContinuousPOD):
        step, decode = modal_steps, modal_bins
        inverse_mass = 1 / native.mass if isinstance(native, ContinuousPOD) else 3.0
        step_args = (native.elements, native.contact, inverse_mass, native.trace_fraction)
        decode_args = (native.xi,)
    else:
        return rollout(model, initial, steps, frames, end)
    native_initial = nested_means(initial, native.cells)
    z = native.encode(native_initial)
    if hasattr(native, "limit"):
        z = native.limit(z)
    states, loads = record_endpoints(z, steps, end / steps, native_initial,
                                    step, step_args, decode, decode_args)
    fields, balance = interpolate_outputs(states, loads, native_initial, len(initial), frames)
    return np.linspace(0, end, frames), fields, balance
