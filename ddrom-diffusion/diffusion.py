"""A reproducible 1D heat-equation DD-FEM tutorial using continuous P1 elements."""
from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import scipy
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.lapack import dpttrf, dpttrs
from threadpoolctl import threadpool_limits


@dataclass(frozen=True)
class Settings:
    tiles: int = 128
    elements: int = 512
    rank: int = 8
    diffusivity: float = 0.03
    dt: float = 0.002
    steps: int = 1200
    training_parents: int = 24
    training_seed: int = 1400
    save_every: int = 20
    repeats: int = 5


class TridiagonalFactor:
    def __init__(self, diagonal, off_diagonal):
        self.diagonal, self.off_diagonal, info = dpttrf(diagonal, off_diagonal)
        if info:
            raise ValueError(f"Tridiagonal Cholesky failed, LAPACK info={info}")

    def solve(self, rhs):
        values, info = dpttrs(self.diagonal, self.off_diagonal, rhs, overwrite_b=True)
        if info:
            raise ValueError(f"Tridiagonal solve failed, LAPACK info={info}")
        return values


class ScalarFactor:
    """Factor a positive system with one interior degree of freedom."""
    def __init__(self, diagonal):
        if not diagonal > 0:
            raise ValueError("Scalar system diagonal must be positive")
        self.diagonal = diagonal

    def solve(self, rhs):
        return rhs / self.diagonal


class FEM:
    """Uniform P1 FEM with its physical Dirichlet entries eliminated."""
    def __init__(self, elements, h, diffusivity, dt):
        self.mass_diagonal = 2*h/3
        self.mass_off = h/6
        self.stiffness_diagonal = 2*diffusivity/h
        self.stiffness_off = -diffusivity/h
        self.system_off = self.mass_off + dt*self.stiffness_off
        system_diagonal = self.mass_diagonal + dt*self.stiffness_diagonal
        if elements == 2:
            self.factor = ScalarFactor(system_diagonal)
        else:
            self.factor = TridiagonalFactor(
                np.full(elements-1, system_diagonal),
                np.full(elements-2, self.system_off),
            )

    def mass(self, u):
        rhs = self.mass_diagonal * u
        rhs[1:] += self.mass_off * u[:-1]
        rhs[:-1] += self.mass_off * u[1:]
        return rhs

    def step(self, u):
        return self.factor.solve(self.mass(u))


def local_matrix_action(diagonal, off_diagonal, values):
    """Apply the untrimmed element assembly to columns on one tile."""
    weighted = diagonal * values
    weighted[[0, -1]] *= 0.5
    weighted[1:] += off_diagonal * values[:-1]
    weighted[:-1] += off_diagonal * values[1:]
    return weighted


class Reduced:
    """Conforming tiles with local POD coordinates and shared endpoint values."""
    def __init__(self, transform, tiles, h, diffusivity, dt):
        self.transform = transform
        self.tiles = tiles
        self.elements = len(transform)-1
        self.mass_action = local_matrix_action(2*h/3, h/6, transform)
        self.local_mass = transform.T @ self.mass_action
        self.local_stiffness = transform.T @ local_matrix_action(
            2*diffusivity/h, -diffusivity/h, transform)
        local_system = self.local_mass + dt*self.local_stiffness

        # Eliminate local latent coordinates, leaving a two-endpoint equation.
        self.interior_factor = cho_factor(local_system[2:, 2:])
        self.interior_from_boundary = cho_solve(self.interior_factor, local_system[2:, :2])
        self.boundary_from_interior = local_system[:2, 2:]
        schur = local_system[:2, :2] - self.boundary_from_interior @ self.interior_from_boundary
        self.interface_factor = TridiagonalFactor(
            np.full(tiles-1, schur[0, 0] + schur[1, 1]),
            np.full(max(0, tiles-2), schur[0, 1]),
        )
        self.projection_factor = cho_factor(self.local_mass[2:, 2:])

    def project(self, full_vector):
        """Preserve initial interface traces and mass-project each tile interior."""
        tile_values = np.lib.stride_tricks.sliding_window_view(
            full_vector, self.elements+1)[::self.elements]
        boundary = tile_values[:, [0, -1]]
        remainder = tile_values - boundary @ self.transform[:, :2].T
        moments = remainder @ self.mass_action[:, 2:]
        interior = cho_solve(self.projection_factor, moments.T).T
        return np.column_stack((boundary, interior))

    def step(self, state):
        rhs = state @ self.local_mass
        particular = cho_solve(self.interior_factor, rhs[:, 2:].T).T
        ports = rhs[:, :2] - particular @ self.boundary_from_interior.T
        # The right equation of tile j and left equation of tile j+1 share a row.
        interface_rhs = ports[:-1, 1] + ports[1:, 0]
        interfaces = np.zeros(self.tiles+1)
        interfaces[1:-1] = self.interface_factor.solve(interface_rhs)
        boundary = np.column_stack((interfaces[:-1], interfaces[1:]))
        interior = particular - boundary @ self.interior_from_boundary.T
        return np.column_stack((boundary, interior))

    def reconstruct(self, state):
        tile_fields = state @ self.transform.T
        return np.r_[tile_fields[:, :-1].ravel(), tile_fields[-1, -1]]


def local_training(settings, x, lifts):
    """Solve independent unit-domain FEM IVPs with prescribed endpoint histories."""
    fem = FEM(settings.elements, 1/settings.elements, settings.diffusivity, settings.dt)
    sampled = []
    provenance = []
    for seed in range(settings.training_seed, settings.training_seed + settings.training_parents):
        rng = np.random.default_rng(seed)
        frequency = rng.uniform(0.3, 7.0, 4)
        sine = rng.normal(size=4)
        cosine = rng.normal(size=4)
        profiles = np.sin(np.outer(x, frequency))*sine + np.cos(np.outer(x, frequency))*cosine
        times = settings.dt*np.arange(settings.steps+1)
        decay = np.exp(-settings.diffusivity*np.outer(times, frequency**2))
        boundary = decay @ profiles[[0, -1]].T
        u = profiles[1:-1].sum(axis=1)
        for step in range(settings.steps+1):
            if step % settings.save_every == 0:
                field = np.r_[boundary[step, 0], u, boundary[step, 1]]
                sampled.append(field - lifts @ boundary[step])
            if step < settings.steps:
                rhs = fem.mass(u)
                boundary_rhs = fem.mass_off*boundary[step] - fem.system_off*boundary[step+1]
                rhs[0] += boundary_rhs[0]
                rhs[-1] += boundary_rhs[1]
                u = fem.factor.solve(rhs)
        provenance.append({"seed": seed, "wavenumbers": frequency.tolist(),
                           "sine_coefficients": sine.tolist(), "cosine_coefficients": cosine.tolist()})
    return np.asarray(sampled), provenance


def learn_basis(snapshots, rank):
    # POD on the interior samples only keeps boundary traces exactly zero.
    _, singular, vectors = scipy.linalg.svd(snapshots[:, 1:-1], full_matrices=False,
                                            lapack_driver="gesdd")
    basis = np.pad(vectors[:rank].T, ((1, 1), (0, 0)))
    return basis, singular


def target_profiles(x, settings):
    """An independent long-domain sine superposition with homogeneous ends."""
    modes = np.array([.27, .62, 1.13, 1.70]) * settings.tiles
    modes = np.maximum(1, np.rint(modes)).astype(int)
    amplitudes = np.array([.45, -.22, .62, .35])
    wave = modes * np.pi/settings.tiles
    sine = np.sin(np.outer(x, wave))
    sine[[0, -1]] = 0
    return sine, wave, amplitudes, modes


def march(step, initial, settings, decode=None):
    state = initial.copy()
    frames = [] if decode is None else [decode(state)]
    decode_seconds = 0.
    for index in range(1, settings.steps+1):
        state = step(state)
        if decode is not None and index % settings.save_every == 0:
            start = perf_counter()
            frames.append(decode(state))
            decode_seconds += perf_counter()-start
    return frames, decode_seconds


def timed_runs(full, reduced, initial, coordinates, settings):
    for _ in range(5):
        full.step(initial)
        reduced.step(coordinates)
    solves = {"full": [], "reduced": []}
    with_frames = {"full": [], "reduced": []}
    reconstruct = {"full": [], "reduced": []}
    frames = {}
    cases = (("full", full.step, initial, lambda u: np.r_[0., u, 0.]),
             ("reduced", reduced.step, coordinates, reduced.reconstruct))
    for repeat in range(settings.repeats):
        order = cases if repeat % 2 == 0 else cases[::-1]
        for name, step, start_state, decode in order:
            start = perf_counter()
            march(step, start_state, settings)
            solves[name].append(perf_counter()-start)
            start = perf_counter()
            frames[name], reconstruction = march(step, start_state, settings, decode)
            with_frames[name].append(perf_counter()-start)
            reconstruct[name].append(reconstruction)
    timing = {"solve_only": solves, "solve_with_saved_frames": with_frames,
              "saved_frame_reconstruction": reconstruct}
    medians = {label: {key: float(np.median(samples)) for key, samples in value.items()}
               for label, value in timing.items()}
    return np.asarray(frames["full"]), np.asarray(frames["reduced"]), timing, medians


def p1_norm_squared(values, h):
    return h/3 * ((values[:, :-1]**2 + values[:, 1:]**2
                   + values[:, :-1]*values[:, 1:]).sum(axis=1))


def statistics(full, reduced, exact, h):
    err = p1_norm_squared(reduced-full, h)
    den = p1_norm_squared(full, h)
    h1_error = np.sum(np.diff(reduced-full, axis=1)**2, axis=1)/h
    h1_den = np.sum(np.diff(full, axis=1)**2, axis=1)/h
    return {
        "initial_relative_l2": float(np.sqrt(err[0]/den[0])),
        "final_relative_l2": float(np.sqrt(err[-1]/den[-1])),
        "maximum_relative_l2": float(np.sqrt(np.max(err/den))),
        "aggregate_evolved_relative_l2": float(np.sqrt(err[1:].sum()/den[1:].sum())),
        "aggregate_evolved_relative_h1_seminorm": float(np.sqrt(h1_error[1:].sum()/h1_den[1:].sum())),
        "maximum_pointwise_absolute": float(np.max(abs(reduced-full))),
        "full_vs_exact_nodal_spatial_interpolant_aggregate_evolved_relative_l2": float(np.sqrt(
            p1_norm_squared((full-exact)[1:], h).sum()/p1_norm_squared(exact[1:], h).sum())),
        "full_maximum_energy_increase": float(np.diff(den).max()),
        "reduced_maximum_energy_increase": float(np.diff(p1_norm_squared(reduced, h)).max()),
    }


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(output, settings):
    if settings.tiles < 3 or not 1 <= settings.rank < settings.elements:
        raise ValueError("Use at least three tiles and a POD rank in [1, elements-1]")
    if settings.save_every < 1:
        raise ValueError("save_every must be positive")
    if settings.steps < settings.save_every or settings.steps % settings.save_every:
        raise ValueError("Steps must be a positive multiple of save_every")
    if settings.repeats < 1:
        raise ValueError("Repeats must be positive")
    snapshot_count = settings.training_parents * (1 + settings.steps // settings.save_every)
    if settings.rank > snapshot_count:
        raise ValueError(f"POD rank {settings.rank} exceeds the {snapshot_count} available training snapshots")
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    local_x = np.linspace(0, 1, settings.elements+1)
    lifts = np.column_stack((1-local_x, local_x))
    snapshots, parents = local_training(settings, local_x, lifts)
    data_seconds = perf_counter()-start
    start = perf_counter()
    basis, singular = learn_basis(snapshots, settings.rank)
    pod_seconds = perf_counter()-start
    np.testing.assert_array_equal(basis[[0, -1]], 0.)
    np.testing.assert_allclose(basis.T@basis, np.eye(settings.rank), rtol=0, atol=2e-13)

    elements = settings.tiles*settings.elements
    h = 1/settings.elements
    x = np.linspace(0, settings.tiles, elements+1)
    t = settings.dt*np.arange(0, settings.steps+1, settings.save_every)
    sine, wave, amplitudes, modes = target_profiles(x, settings)
    initial = sine @ amplitudes
    start = perf_counter()
    full_solver = FEM(elements, h, settings.diffusivity, settings.dt)
    full_setup = perf_counter()-start
    start = perf_counter()
    reduced_solver = Reduced(np.column_stack((lifts, basis)), settings.tiles,
                             h, settings.diffusivity, settings.dt)
    coordinates = reduced_solver.project(initial)
    reduced_setup = perf_counter()-start
    print(f"Training rows {len(snapshots)}; full DOFs {elements-1}; "
          f"reduced DOFs {settings.tiles*(settings.rank+1)-1}", flush=True)

    full, reduced, timings, medians = timed_runs(
        full_solver, reduced_solver, initial[1:-1], coordinates, settings)
    exact = (np.exp(-settings.diffusivity * np.outer(t, wave**2))*amplitudes) @ sine.T
    errors = statistics(full, reduced, exact, h)
    for key in ("full_maximum_energy_increase", "reduced_maximum_energy_increase"):
        if errors[key] > 1e-11:
            raise ValueError(f"Discrete diffusion energy increased: {key}")
    if not np.isfinite(reduced).all():
        raise ValueError("Nonfinite reduced solution")
    path = output / "results.npz"
    np.savez_compressed(path, t=t, x=x, full=full, reduced=reduced,
                        interfaces=np.arange(settings.tiles+1), singular_values=singular,
                        local_x=local_x, local_basis=basis, local_snapshots=snapshots,
                        local_parent_seed=np.repeat([p["seed"] for p in parents], len(t)),
                        local_snapshot_time=np.tile(t, settings.training_parents))
    results = {
        "settings": asdict(settings), "training_parents": parents,
        "global_initial_sine_modes": modes.tolist(), "global_initial_amplitudes": amplitudes.tolist(),
        "full_free_dofs": elements-1, "reduced_free_dofs": settings.tiles*(settings.rank+1)-1,
        "reduced_shared_interface_dofs": settings.tiles-1,
        "metric": "P1 mass L2 and P1 gradient H1 seminorm; evolved aggregates exclude t=0",
        "offline_seconds": {"local_data_generation": data_seconds, "pod_svd": pod_seconds},
        "global_setup_seconds": {"full_factor": full_setup,
                                 "reduced_assembly_factor_and_initial_projection": reduced_setup},
        "timing_samples_seconds": timings, "timing_median_seconds": medians,
        "online_speedup": {key: medians[key]["full"]/medians[key]["reduced"]
                           for key in ("solve_only", "solve_with_saved_frames")},
        "relative_errors": errors, "results_sha256": sha256(path),
        "source_sha256": sha256(Path(__file__)),
        "platform": platform.platform(), "python": sys.version, "numpy": np.__version__,
        "scipy": scipy.__version__, "blas_threads": 1,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    print(f"Worst relative L2 {errors['maximum_relative_l2']:.3e}; "
          f"speedup {results['online_speedup']}", flush=True)
    return results


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rank", type=int, default=Settings.rank)
    parser.add_argument("--tiles", type=int, default=Settings.tiles)
    parser.add_argument("--elements", type=int, default=Settings.elements)
    parser.add_argument("--repeats", type=int, default=Settings.repeats)
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args.output, Settings(rank=args.rank, tiles=args.tiles,
                                  elements=args.elements, repeats=args.repeats))
