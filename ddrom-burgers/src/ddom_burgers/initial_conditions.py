"""Independent parameter sampling and parameterized initial states."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol

import numpy as np
import numpy.typing as npt

from .indexing import StateLayout, SubdomainLayout
from .metadata import sha256_array, stable_json_hash

Float64Vector = npt.NDArray[np.float64]
Float64Matrix = npt.NDArray[np.float64]
Int8Matrix = npt.NDArray[np.int8]

INITIAL_CONDITION_PARAMETERS_SCHEMA_VERSION = "ddom_burgers.initial_condition_parameters.v2"


class RandomGenerator(Protocol):
    def uniform(
        self,
        low: float,
        high: float,
        size: tuple[int, int],
    ) -> npt.NDArray[np.floating[Any]]:
        raise NotImplementedError

    def binomial(
        self,
        n: int,
        p: float,
        size: tuple[int, int],
    ) -> npt.NDArray[np.integer[Any]]:
        raise NotImplementedError


@dataclass(frozen=True)
class InitialConditionParameters:
    """Resolved coefficients and optional generating coordinates for one IC."""

    mu: Float64Matrix
    gamma: Float64Matrix | None = None
    xi: Int8Matrix | None = None
    eta: Int8Matrix | None = None

    def __post_init__(self) -> None:
        mu = np.ascontiguousarray(self.mu, dtype=np.float64)
        if mu.ndim != 2 or mu.shape[0] < 1 or mu.shape[1:] != (2,):
            raise ValueError(f"mu must have nonempty shape (nsub,2), got {mu.shape}")
        if not np.all(np.isfinite(mu)):
            raise ValueError("mu must be finite")

        coordinate_presence = (
            self.gamma is not None,
            self.xi is not None,
            self.eta is not None,
        )
        if any(coordinate_presence) and not all(coordinate_presence):
            raise ValueError("gamma, xi, and eta must be present together")

        if not any(coordinate_presence):
            mu.setflags(write=False)
            object.__setattr__(self, "mu", mu)
            return

        gamma = np.ascontiguousarray(self.gamma, dtype=np.float64)
        xi_raw = np.asarray(self.xi)
        eta_raw = np.asarray(self.eta)
        if xi_raw.dtype.kind not in "iu" or eta_raw.dtype.kind not in "iu":
            raise TypeError("xi and eta must contain integer Bernoulli coordinates")
        if (
            gamma.shape != mu.shape
            or xi_raw.shape != mu.shape
            or eta_raw.shape != mu.shape
        ):
            raise ValueError("gamma, xi, eta, and mu must all have shape (nsub,2)")
        if not np.all(np.isfinite(gamma)) or np.any(gamma <= 0.0):
            raise ValueError("gamma coordinates must be finite and strictly positive")
        if not np.all(np.isin(xi_raw, (0, 1))):
            raise ValueError("xi coordinates must be Bernoulli values 0 or 1")
        if not np.all(np.isin(eta_raw, (0, 1))):
            raise ValueError("eta coordinates must be Bernoulli values 0 or 1")
        xi = np.ascontiguousarray(xi_raw, dtype=np.int8)
        eta = np.ascontiguousarray(eta_raw, dtype=np.int8)
        expected = np.power(-1.0, eta.astype(np.int64)) * gamma * xi
        if not np.array_equal(mu, expected):
            raise ValueError("mu must equal (-1)**eta * gamma * xi exactly")
        for array in (gamma, xi, eta, mu):
            array.setflags(write=False)
        object.__setattr__(self, "gamma", gamma)
        object.__setattr__(self, "xi", xi)
        object.__setattr__(self, "eta", eta)
        object.__setattr__(self, "mu", mu)

    @property
    def nsub(self) -> int:
        return int(self.mu.shape[0])

    @property
    def representation(self) -> str:
        return "coordinates" if self.gamma is not None else "mu"

    def to_canonical_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "schema_version": INITIAL_CONDITION_PARAMETERS_SCHEMA_VERSION,
            "representation": self.representation,
            "mu": self.mu.tolist(),
            "coefficient_shape": list(self.mu.shape),
            "parameter_tying": False,
            "ordering": "columns_[u,v]",
        }
        if self.gamma is not None and self.xi is not None and self.eta is not None:
            result.update(
                {
                    "gamma": self.gamma.tolist(),
                    "xi": self.xi.astype(int).tolist(),
                    "eta": self.eta.astype(int).tolist(),
                    "coordinate_shape": list(self.gamma.shape),
                }
            )
        return result

    def to_npz_arrays(self) -> dict[str, npt.NDArray[Any]]:
        result: dict[str, npt.NDArray[Any]] = {"mu": self.mu.copy()}
        if self.gamma is not None and self.xi is not None and self.eta is not None:
            result.update(
                {
                    "gamma": self.gamma.copy(),
                    "xi": self.xi.copy(),
                    "eta": self.eta.copy(),
                }
            )
        return result

    def parameter_hash(self) -> str:
        payload = {
            "representation": self.representation,
            "mu": sha256_array(self.mu),
        }
        if self.gamma is not None and self.xi is not None and self.eta is not None:
            payload.update(
                {
                    "gamma": sha256_array(self.gamma),
                    "xi": sha256_array(self.xi),
                    "eta": sha256_array(self.eta),
                }
            )
        return stable_json_hash(payload)

    def mu_hash(self) -> str:
        """Identify the realized coefficients independently of their origin."""

        return stable_json_hash({"mu": sha256_array(self.mu)})

    @classmethod
    def from_mu(
        cls,
        mu: npt.ArrayLike,
    ) -> "InitialConditionParameters":
        """Store explicit coefficients without inventing generating coordinates."""

        return cls(mu=np.asarray(mu, dtype=np.float64))

    @classmethod
    def from_coordinates(
        cls,
        gamma: npt.ArrayLike,
        xi: npt.ArrayLike,
        eta: npt.ArrayLike,
    ) -> "InitialConditionParameters":
        """Validate generating coordinates and compute their resolved ``mu``."""

        gamma_array = np.asarray(gamma, dtype=np.float64)
        xi_array = np.asarray(xi)
        eta_array = np.asarray(eta)
        if (
            gamma_array.ndim != 2
            or gamma_array.shape[0] < 1
            or gamma_array.shape[1:] != (2,)
        ):
            raise ValueError(
                "gamma must have nonempty shape (nsub,2), "
                f"got {gamma_array.shape}"
            )
        if xi_array.dtype.kind not in "iu" or eta_array.dtype.kind not in "iu":
            raise TypeError("xi and eta must contain integer Bernoulli coordinates")
        if xi_array.shape != gamma_array.shape or eta_array.shape != gamma_array.shape:
            raise ValueError("gamma, xi, and eta must all have shape (nsub,2)")
        if not np.all(np.isfinite(gamma_array)) or np.any(gamma_array <= 0.0):
            raise ValueError("gamma coordinates must be finite and strictly positive")
        if not np.all(np.isin(xi_array, (0, 1))):
            raise ValueError("xi coordinates must be Bernoulli values 0 or 1")
        if not np.all(np.isin(eta_array, (0, 1))):
            raise ValueError("eta coordinates must be Bernoulli values 0 or 1")
        mu = (
            np.power(-1.0, eta_array.astype(np.int64))
            * gamma_array
            * xi_array
        )
        return cls(mu=mu, gamma=gamma_array, xi=xi_array, eta=eta_array)

    @classmethod
    def from_canonical_dict(
        cls,
        value: Mapping[str, Any],
    ) -> "InitialConditionParameters":
        schema_version = value.get(
            "schema_version", INITIAL_CONDITION_PARAMETERS_SCHEMA_VERSION
        )
        if schema_version != INITIAL_CONDITION_PARAMETERS_SCHEMA_VERSION:
            raise ValueError(f"unsupported initial-condition parameter schema {schema_version!r}")
        representation = value["representation"]
        if representation == "mu":
            return cls.from_mu(value["mu"])
        if representation == "coordinates":
            result = cls.from_coordinates(
                value["gamma"],
                value["xi"],
                value["eta"],
            )
            supplied_mu = np.asarray(value["mu"], dtype=np.float64)
            if not np.array_equal(result.mu, supplied_mu):
                raise ValueError(
                    "canonical mu must equal (-1)**eta * gamma * xi exactly"
                )
            return result
        raise ValueError(
            "initial-condition parameter representation must be 'mu' or "
            "'coordinates'"
        )

    @classmethod
    def from_npz_arrays(
        cls,
        arrays: Mapping[str, npt.ArrayLike],
    ) -> "InitialConditionParameters":
        supplied = set(arrays)
        if supplied == {"mu"}:
            return cls.from_mu(arrays["mu"])
        if supplied in ({"gamma", "xi", "eta"}, {"gamma", "xi", "eta", "mu"}):
            result = cls.from_coordinates(
                arrays["gamma"],
                arrays["xi"],
                arrays["eta"],
            )
            if "mu" in arrays and not np.array_equal(
                result.mu,
                np.asarray(arrays["mu"], dtype=np.float64),
            ):
                raise ValueError("NPZ mu must equal (-1)**eta * gamma * xi exactly")
            return result
        raise ValueError(
            "parameter NPZ keys must be ['mu'] or ['eta', 'gamma', 'xi'] "
            f"(optionally with derived 'mu'), got {sorted(supplied)}"
        )


def sample_initial_condition_parameters(
    layout: SubdomainLayout,
    rng: RandomGenerator,
    *,
    p_xi: float,
    p_eta: float,
    gamma_low: float = 0.5,
    gamma_high: float = 1.5,
) -> InitialConditionParameters:
    """Draw independent ``gamma``, ``xi``, and ``eta`` coordinates.

    Three distinct random calls are made, each for the full ``(nsub,2)``
    coordinate array.  No coordinate is reused across fields, subdomains, or
    periodic seams.  ``p_xi`` is the probability that a coordinate is active,
    while ``p_eta`` is the probability that an active coordinate is negative.
    """

    if not isinstance(layout, SubdomainLayout):
        raise TypeError("layout must be SubdomainLayout")
    low = float(gamma_low)
    high = float(gamma_high)
    xi_probability = float(p_xi)
    eta_probability = float(p_eta)
    if not (np.isfinite(low) and np.isfinite(high) and 0.0 < low < high):
        raise ValueError("gamma bounds must be finite with 0 < low < high")
    if not (np.isfinite(xi_probability) and 0.0 <= xi_probability <= 1.0):
        raise ValueError("p_xi must be finite and lie in [0,1]")
    if not (np.isfinite(eta_probability) and 0.0 <= eta_probability <= 1.0):
        raise ValueError("p_eta must be finite and lie in [0,1]")
    shape = (layout.nsub, 2)
    gamma = np.asarray(rng.uniform(low, high, size=shape), dtype=np.float64)
    xi = np.asarray(rng.binomial(1, xi_probability, size=shape), dtype=np.int8)
    eta = np.asarray(rng.binomial(1, eta_probability, size=shape), dtype=np.int8)
    if gamma.shape != shape or xi.shape != shape or eta.shape != shape:
        raise ValueError("random generator returned an unexpected coordinate shape")
    return InitialConditionParameters.from_coordinates(gamma, xi, eta)


def parameterized_sinusoid_state(
    layout: SubdomainLayout,
    parameters: InitialConditionParameters,
) -> Float64Vector:
    """Evaluate the approved independent piecewise sinusoidal initial state."""

    if not isinstance(layout, SubdomainLayout):
        raise TypeError("layout must be SubdomainLayout")
    if not isinstance(parameters, InitialConditionParameters):
        raise TypeError("parameters must be InitialConditionParameters")
    if parameters.nsub != layout.nsub:
        raise ValueError(
            f"parameters have nsub={parameters.nsub}, layout has nsub={layout.nsub}"
        )
    phi = np.sin(2.0 * np.pi * layout.grid.X) * np.sin(2.0 * np.pi * layout.grid.Y)
    u = np.empty((layout.grid.Ny, layout.grid.Nx), dtype=np.float64)
    v = np.empty_like(u)
    for sid in range(layout.nsub):
        j_slice, i_slice = layout.global_slices(sid)
        local_phi = phi[j_slice, i_slice]
        u[j_slice, i_slice] = parameters.mu[sid, 0] * local_phi
        v[j_slice, i_slice] = parameters.mu[sid, 1] * local_phi
    return StateLayout(Nx=layout.grid.Nx, Ny=layout.grid.Ny).pack(u, v)
