"""Field, speed, energy, and exact-solution diagnostics for FOM trajectories."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ..exact_solution import analytic_exact_state
from ..grid import CellCenteredGrid
from ..indexing import StateLayout


def _trajectory_inputs(
    grid: CellCenteredGrid,
    times: npt.ArrayLike,
    states: npt.ArrayLike,
) -> tuple[np.ndarray, np.ndarray, StateLayout]:
    if not isinstance(grid, CellCenteredGrid):
        raise TypeError("grid must be CellCenteredGrid")
    t = np.ascontiguousarray(times, dtype=np.float64)
    x = np.ascontiguousarray(states, dtype=np.float64)
    layout = StateLayout(Nx=grid.Nx, Ny=grid.Ny)
    if t.ndim != 1 or t.size < 1 or not np.all(np.isfinite(t)):
        raise ValueError("times must be a nonempty finite one-dimensional array")
    if x.shape != (t.size, layout.state_size) or not np.all(np.isfinite(x)):
        raise ValueError(
            f"states must have shape ({t.size},{layout.state_size}) with finite entries"
        )
    return t, x, layout


def compute_trajectory_diagnostics(
    grid: CellCenteredGrid,
    times: npt.ArrayLike,
    states: npt.ArrayLike,
) -> dict[str, np.ndarray]:
    """Compute u/v/speed extrema, L2 norms, and cell-area weighted energy."""

    t, x, layout = _trajectory_inputs(grid, times, states)
    u = x[:, layout.u_slice]
    v = x[:, layout.v_slice]
    speed_squared = u * u + v * v
    speed = np.sqrt(speed_squared)
    area = grid.dx * grid.dy
    arrays = {
        "times": t,
        "u_min": np.min(u, axis=1),
        "u_max": np.max(u, axis=1),
        "v_min": np.min(v, axis=1),
        "v_max": np.max(v, axis=1),
        "speed_min": np.min(speed, axis=1),
        "speed_max": np.max(speed, axis=1),
        "u_l2": np.sqrt(area * np.sum(u * u, axis=1)),
        "v_l2": np.sqrt(area * np.sum(v * v, axis=1)),
        "speed_l2": np.sqrt(area * np.sum(speed_squared, axis=1)),
        "energy": 0.5 * area * np.sum(speed_squared, axis=1),
    }
    return {
        name: np.ascontiguousarray(value, dtype=np.float64)
        for name, value in arrays.items()
    }


def state_error_metrics(
    grid: CellCenteredGrid,
    state: npt.ArrayLike,
    reference: npt.ArrayLike,
) -> dict[str, float]:
    """Return component and combined absolute/relative L2 and Linfinity errors."""

    layout = StateLayout(Nx=grid.Nx, Ny=grid.Ny)
    value = np.asarray(state, dtype=np.float64)
    exact = np.asarray(reference, dtype=np.float64)
    if value.shape != (layout.state_size,) or exact.shape != (layout.state_size,):
        raise ValueError("state and reference must match the grid state size")
    if not np.all(np.isfinite(value)) or not np.all(np.isfinite(exact)):
        raise ValueError("state and reference must be finite")
    area = grid.dx * grid.dy
    tiny = np.finfo(np.float64).tiny
    result: dict[str, float] = {}
    components: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "u": (value[layout.u_slice], exact[layout.u_slice]),
        "v": (value[layout.v_slice], exact[layout.v_slice]),
    }
    component_differences: list[np.ndarray] = []
    component_references: list[np.ndarray] = []
    for name, (current, target) in components.items():
        difference = current - target
        component_differences.append(difference)
        component_references.append(target)
        l2_abs = float(np.sqrt(area * np.dot(difference, difference)))
        l2_ref = float(np.sqrt(area * np.dot(target, target)))
        linf_abs = float(np.max(np.abs(difference)))
        linf_ref = float(np.max(np.abs(target)))
        result[f"{name}_l2_abs"] = l2_abs
        result[f"{name}_l2_rel"] = l2_abs / max(l2_ref, tiny)
        result[f"{name}_linf_abs"] = linf_abs
        result[f"{name}_linf_rel"] = linf_abs / max(linf_ref, tiny)

    du, dv = component_differences
    eu, ev = component_references
    state_l2_abs = float(np.sqrt(area * (np.dot(du, du) + np.dot(dv, dv))))
    state_l2_ref = float(np.sqrt(area * (np.dot(eu, eu) + np.dot(ev, ev))))
    state_linf_abs = float(np.max(np.sqrt(du * du + dv * dv)))
    state_linf_ref = float(np.max(np.sqrt(eu * eu + ev * ev)))
    result.update(
        {
            "state_l2_abs": state_l2_abs,
            "state_l2_rel": state_l2_abs / max(state_l2_ref, tiny),
            "state_linf_abs": state_linf_abs,
            "state_linf_rel": state_linf_abs / max(state_linf_ref, tiny),
        }
    )
    return result


def analytic_error_history(
    grid: CellCenteredGrid,
    times: npt.ArrayLike,
    states: npt.ArrayLike,
    *,
    nu: float,
    a0: float = 2.0,
    k: float | None = None,
) -> dict[str, np.ndarray]:
    """Evaluate exact-solution errors at every stored output time."""

    t, x, _ = _trajectory_inputs(grid, times, states)
    names = (
        "u_l2_abs",
        "u_l2_rel",
        "u_linf_abs",
        "u_linf_rel",
        "v_l2_abs",
        "v_l2_rel",
        "v_linf_abs",
        "v_linf_rel",
        "state_l2_abs",
        "state_l2_rel",
        "state_linf_abs",
        "state_linf_rel",
    )
    result = {name: np.empty(t.size, dtype=np.float64) for name in names}
    for index, current_time in enumerate(t):
        exact = analytic_exact_state(
            grid,
            t=float(current_time),
            nu=float(nu),
            a0=float(a0),
            k=k,
        )
        metrics = state_error_metrics(grid, x[index], exact)
        for name in names:
            result[name][index] = metrics[name]
    return {"times": t.copy(), **result}


__all__ = [
    "analytic_error_history",
    "compute_trajectory_diagnostics",
    "state_error_metrics",
]
