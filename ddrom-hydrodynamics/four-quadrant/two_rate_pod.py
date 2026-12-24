"""Conservative adaptive 6×6 POD elements coupled to DG(0) shock subcells."""

from functools import cache
from pathlib import Path

import numpy as np
from numba import njit

from euler2d import add_face

PATCH = 6
SMOOTH = 2
GROUP = PATCH // SMOOTH
MODES = Path(__file__).resolve().parent / "results" / "two-rate-pod-modes.npy"


@cache
def decoder():
    """Map four 3×3 averages into the mean-plus-three-mode native POD space."""
    basis = np.column_stack((np.ones(36), np.load(MODES) * PATCH))
    averages = basis.reshape(2, 3, 2, 3, 4).mean(axis=(1, 3)).reshape(4, 4)
    weights = np.linalg.solve(averages.T, basis.T).T
    return np.ascontiguousarray(weights)


@njit(cache=True, inline="always")
def sample(values, fine, cell, weights, out):
    if fine:
        for k in range(4):
            out[k] = values[cell, k]
    else:
        for k in range(4):
            a = values[0, k]
            out[k] = (
                a
                + weights[cell, 1] * (values[1, k] - a)
                + weights[cell, 2] * (values[2, k] - a)
                + weights[cell, 3] * (values[3, k] - a)
            )


@njit(cache=True)
def unpack(state, fine, weights):
    m = len(fine)
    out = np.empty((m * PATCH, m * PATCH, 4))
    for i in range(m):
        for j in range(m):
            for y in range(PATCH):
                for x in range(PATCH):
                    sample(
                        state[i, j],
                        fine[i, j],
                        y * PATCH + x,
                        weights,
                        out[i * PATCH + y, j * PATCH + x],
                    )
    return out


@njit(cache=True)
def adapt(state, fine, weights, threshold):
    """Decide from the current state, including jumps between patch means."""
    m = len(fine)
    means = np.empty_like(fine, dtype=np.float64)
    spans = np.empty_like(means)
    for i in range(m):
        for j in range(m):
            n = 36 if fine[i, j] else 4
            rhos = state[i, j, :n, 0]
            means[i, j] = rhos.sum() / n
            spans[i, j] = rhos.max() - rhos.min()
    refined = coarsened = 0
    cells = np.empty((36, 4))
    for i in range(m):
        for j in range(m):
            rho = means[i, j]
            jump = max(
                spans[i, j],
                abs(means[max(0, i - 1), j] - rho),
                abs(means[min(m - 1, i + 1), j] - rho),
                abs(means[i, max(0, j - 1)] - rho),
                abs(means[i, min(m - 1, j + 1)] - rho),
            )
            # Coarsen at half the refinement threshold to avoid chattering.
            needed = jump > threshold * rho * (0.5 if fine[i, j] else 1.0)
            if needed == fine[i, j]:
                continue
            if needed:
                for cell in range(36):
                    sample(state[i, j], False, cell, weights, cells[cell])
                state[i, j, :, :] = cells
                refined += 1
            else:
                for y in range(2):
                    for x in range(2):
                        for k in range(4):
                            total = 0.0
                            for dy in range(GROUP):
                                for dx in range(GROUP):
                                    total += state[
                                        i,
                                        j,
                                        (y * GROUP + dy) * PATCH + x * GROUP + dx,
                                        k,
                                    ]
                            cells[2 * y + x, k] = total / (GROUP * GROUP)
                state[i, j, :4, :] = cells[:4, :]
                coarsened += 1
            fine[i, j] = needed
    return refined, coarsened


@njit(cache=True, inline="always")
def slot(cell, fine):
    return cell if fine else (cell // PATCH // GROUP) * 2 + cell % PATCH // GROUP


@njit(cache=True, inline="always")
def face(
    state,
    dest,
    fine,
    weights,
    i,
    j,
    ii,
    jj,
    left_cell,
    right_cell,
    axis,
    width,
    exterior,
    courant,
    flux,
    left,
    right,
    boundary,
):
    """One oriented flux provides both updates with the appropriate subcell areas."""
    fl, fr = fine[i, j], fine[ii, jj]
    sample(state[i, j], fl, left_cell, weights, left)
    sample(state[ii, jj], fr, right_cell, weights, right)
    for k in range(4):
        flux[k] = 0.0
    add_face(flux, left, right, axis)
    a, b = slot(left_cell, fl), slot(right_cell, fr)
    wl = courant * width / (1 if fl else GROUP * GROUP)
    wr = courant * width / (1 if fr else GROUP * GROUP)
    for k in range(4):
        if exterior >= 0:
            dest[i, j, a, k] -= wl * flux[k]
        if exterior <= 0:
            dest[ii, jj, b, k] += wr * flux[k]
        if exterior:
            boundary[k] -= exterior * width * flux[k]


@njit(cache=True)
def copy_active(state, dest, fine):
    for i in range(len(fine)):
        for j in range(len(fine)):
            n = 36 if fine[i, j] else 4
            for s in range(n):
                for k in range(4):
                    dest[i, j, s, k] = state[i, j, s, k]


# Partition faces by the fastest incident patch. Each partition is conservative.
SMOOTH_FACES, FINE_FACES = 1, 2


@njit(cache=True)
def add_fluxes(state, dest, fine, weights, courant, group):
    m = len(fine)
    boundary = np.zeros(4)
    flux, left, right = np.empty(4), np.empty(4), np.empty(4)
    for i in range(m):
        for j in range(m):
            is_fine = fine[i, j]
            own = (group == FINE_FACES) == is_fine
            if group == SMOOTH_FACES and is_fine:
                continue
            spacing = 1 if is_fine else GROUP
            for axis in range(2):
                normal = 1 if axis == 0 else PATCH
                tangent = PATCH if axis == 0 else 1
                if own:
                    patch = state[i, j]
                    updated = dest[i, j]
                    scale = courant * spacing / (spacing * spacing)
                    for offset in range(spacing // 2, PATCH, spacing):
                        base = offset * tangent
                        for cut in range(spacing, PATCH, spacing):
                            b = base + cut * normal
                            a = b - normal
                            for k in range(4):
                                flux[k] = 0.0
                            if spacing == 1:
                                add_face(flux, patch[a], patch[b], axis)
                                left_slot, right_slot = a, b
                            else:
                                sample(patch, False, a, weights, left)
                                sample(patch, False, b, weights, right)
                                add_face(flux, left, right, axis)
                                left_slot, right_slot = slot(a, False), slot(b, False)
                            for k in range(4):
                                updated[left_slot, k] -= scale * flux[k]
                                updated[right_slot, k] += scale * flux[k]
                position = j if axis == 0 else i
                if own and position == 0:
                    for offset in range(spacing // 2, PATCH, spacing):
                        cell = offset * tangent
                        face(
                            state,
                            dest,
                            fine,
                            weights,
                            i,
                            j,
                            i,
                            j,
                            cell,
                            cell,
                            axis,
                            spacing,
                            -1,
                            courant,
                            flux,
                            left,
                            right,
                            boundary,
                        )
                exterior = int(position == m - 1)
                ii = i + int(axis == 1 and not exterior)
                jj = j + int(axis == 0 and not exterior)
                touches_fine = is_fine or fine[ii, jj]
                if (group == FINE_FACES) != touches_fine:
                    continue
                width = 1 if touches_fine else GROUP
                for offset in range(width // 2, PATCH, width):
                    b = offset * tangent
                    a = b + (PATCH - 1) * normal
                    face(
                        state,
                        dest,
                        fine,
                        weights,
                        i,
                        j,
                        ii,
                        jj,
                        a,
                        a if exterior else b,
                        axis,
                        width,
                        exterior,
                        courant,
                        flux,
                        left,
                        right,
                        boundary,
                    )
    return boundary


@njit(cache=True)
def advance_local(
    state,
    dest,
    fine,
    weights,
    courant,
    first,
    smooth_delta,
    smooth_boundary,
):
    """Two fine Euler substeps share a frozen smooth-only residual.

    Each mixed interface uses one fresh flux per fine step, distributed with opposite
    signs to both patches. The midpoint includes the first half of the smooth flux
    and the first mixed-interface contribution. Retagging occurs at synchronization.
    """
    if first:
        smooth_delta.fill(0.0)
        smooth_boundary[:] = add_fluxes(
            state, smooth_delta, fine, weights, courant, SMOOTH_FACES
        )
    copy_active(state, dest, fine)
    for i in range(len(fine)):
        for j in range(len(fine)):
            if not fine[i, j]:
                for cell in range(4):
                    for k in range(4):
                        dest[i, j, cell, k] += smooth_delta[i, j, cell, k]
    return smooth_boundary + add_fluxes(state, dest, fine, weights, courant, FINE_FACES)


@njit(cache=True)
def mass(state, fine):
    total = np.zeros(4)
    for i in range(len(fine)):
        for j in range(len(fine)):
            n = 36 if fine[i, j] else 4
            for s in range(n):
                for k in range(4):
                    total[k] += state[i, j, s, k] / n
    return total / fine.size


@njit(cache=True)
def project_outputs(q, side):
    """Exact cell averages of a piecewise-constant native history on a uniform mesh."""
    n = q.shape[1]
    if n == side:
        return q
    out = np.empty((len(q), side, side, 4))
    # On the shared integer lattice native cells have width side, output cells n.
    for t in range(len(q)):
        for i in range(side):
            for j in range(side):
                for k in range(4):
                    out[t, i, j, k] = 0.0
                for a in range(i * n // side, ((i + 1) * n - 1) // side + 1):
                    dy = min((i + 1) * n, (a + 1) * side) - max(i * n, a * side)
                    for b in range(j * n // side, ((j + 1) * n - 1) // side + 1):
                        dx = min((j + 1) * n, (b + 1) * side) - max(j * n, b * side)
                        weight = dx * dy / (n * n)
                        for k in range(4):
                            out[t, i, j, k] += weight * q[t, a, b, k]
    return out


def solve_two_rate(
    initial,
    steps,
    *,
    end=0.25,
    frames=25,
    side=512,
    threshold=0.2,
    interval=6,
    all_dg=False,
    observer=None,
):
    """Advance 6×6 patches and return conservative cell averages on the output mesh.

    An optional observer(step, native_field, dg_patch_mask, conservation_defect)
    sees the initial state and every fine step. all_dg selects the exact DG control.
    """
    n = len(initial)
    if (
        initial.shape != (n, n, 4)
        or not n
        or n % PATCH
        or frames < 2
        or steps < 1
        or steps % 2
        or steps % (frames - 1)
        or interval < 2
        or interval % 2
        or threshold < 0
        or side < 1
    ):
        raise ValueError(
            "Incompatible patch grid, time steps, sensor, or output schedule"
        )
    m = n // PATCH
    weights = decoder()
    state = (
        initial.reshape(m, PATCH, m, PATCH, 4)
        .transpose(0, 2, 1, 3, 4)
        .reshape(m, m, 36, 4)
        .copy()
    )
    dest = np.empty_like(state)
    fine = np.ones((m, m), bool)
    smooth_delta = np.empty((m, m, 4, 4))
    smooth_boundary = np.empty(4)
    net = np.zeros(4)
    base = initial.mean(axis=(0, 1))
    dt = end / steps
    stride = steps // (frames - 1)
    history = np.empty((frames, n, n, 4))
    for step in range(steps + 1):
        if not all_dg and step < steps and step % interval == 0:
            adapt(state, fine, weights, threshold)
        if step % stride == 0 or observer is not None:
            q = unpack(state, fine, weights)
            if step % stride == 0:
                history[step // stride] = q
            if observer is not None:
                observer(step, q, fine, mass(state, fine) - base - net)
        if step < steps:
            boundary = advance_local(
                state,
                dest,
                fine,
                weights,
                n * dt,
                step % 2 == 0,
                smooth_delta,
                smooth_boundary,
            )
            net += dt / n * boundary
            state, dest = dest, state
    return project_outputs(history, side)
