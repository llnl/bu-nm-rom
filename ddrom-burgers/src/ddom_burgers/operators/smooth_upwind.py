"""Differentiable smooth-upwind velocity splitting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Float64Vector = npt.NDArray[np.float64]


@dataclass(frozen=True)
class SmoothSplitEvaluation:
    speed: Float64Vector
    positive: Float64Vector
    negative: Float64Vector
    dpositive_da: Float64Vector
    dnegative_da: Float64Vector
    epsilon_up: float

    def __post_init__(self) -> None:
        arrays = []
        shape: tuple[int, ...] | None = None
        for name in (
            "speed",
            "positive",
            "negative",
            "dpositive_da",
            "dnegative_da",
        ):
            value = np.ascontiguousarray(getattr(self, name), dtype=np.float64)
            if value.ndim != 1:
                raise ValueError(f"{name} must be one-dimensional")
            if shape is None:
                shape = value.shape
            elif value.shape != shape:
                raise ValueError("smooth split arrays must have identical shapes")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} contains nonfinite values")
            value.setflags(write=False)
            arrays.append((name, value))
        epsilon = float(self.epsilon_up)
        if not np.isfinite(epsilon) or epsilon <= 0.0:
            raise ValueError("epsilon_up must be finite and positive")
        for name, value in arrays:
            object.__setattr__(self, name, value)
        object.__setattr__(self, "epsilon_up", epsilon)


def smooth_split(a: npt.ArrayLike, *, epsilon_up: float) -> SmoothSplitEvaluation:
    """Return ``a+``, ``a-`` and their analytic derivatives."""

    velocity = np.ascontiguousarray(a, dtype=np.float64)
    if velocity.ndim != 1:
        raise ValueError("a must be one-dimensional")
    if not np.all(np.isfinite(velocity)):
        raise ValueError("a contains nonfinite values")
    epsilon = float(epsilon_up)
    if not np.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon_up must be finite and positive")
    speed = np.sqrt(velocity * velocity + epsilon * epsilon)
    ratio = velocity / speed
    positive = 0.5 * (velocity + speed)
    negative = 0.5 * (velocity - speed)
    dpositive = 0.5 * (1.0 + ratio)
    dnegative = 0.5 * (1.0 - ratio)
    return SmoothSplitEvaluation(
        speed=speed,
        positive=positive,
        negative=negative,
        dpositive_da=dpositive,
        dnegative_da=dnegative,
        epsilon_up=epsilon,
    )


def smooth_upwind_flux(
    a: npt.ArrayLike,
    w_minus: npt.ArrayLike,
    w_plus: npt.ArrayLike,
    *,
    epsilon_up: float,
) -> Float64Vector:
    """Evaluate ``a+(a) w_minus + a-(a) w_plus``."""

    velocity = np.asarray(a, dtype=np.float64)
    left = np.asarray(w_minus, dtype=np.float64)
    right = np.asarray(w_plus, dtype=np.float64)
    if velocity.ndim != 1 or left.shape != velocity.shape or right.shape != velocity.shape:
        raise ValueError("a, w_minus, and w_plus must have identical 1D shapes")
    split = smooth_split(velocity, epsilon_up=epsilon_up)
    result = split.positive * left + split.negative * right
    if not np.all(np.isfinite(result)):
        raise ValueError("smooth-upwind flux contains nonfinite values")
    return np.ascontiguousarray(result, dtype=np.float64)


__all__ = ["SmoothSplitEvaluation", "smooth_split", "smooth_upwind_flux"]
