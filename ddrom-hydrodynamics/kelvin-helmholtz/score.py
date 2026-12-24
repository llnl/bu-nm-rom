"""Score periodic KH FEM trajectories in the same physical space–time norm."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from math import gcd, isfinite, lcm
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.integrate import trapezoid
from skfem import Basis, BilinearForm, ElementTriP2, MeshTri, asm
from skfem.models.poisson import mass
from skfem.quadrature import get_quadrature_tri
from threadpoolctl import threadpool_limits


FIELDS = ("velocity", "vorticity")
FEM_FAMILIES = ("fine_fem", "coarse_fem")
REDUCED_FAMILIES = ("pod", "autoencoder")
PHYSICS = (
    "Lx", "Ly", "nu", "delta", "amplitude", "subharmonic_amplitude", "subharmonic_phase",
    "long_wave_amplitude", "long_wave_phase", "extra_long_wave_amplitude", "extra_long_wave_phase",
)
WIDTHS = (1, 2, 4, 8)


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class Mesh:
    basis: Basis
    cells: np.ndarray
    n: int
    width: int

    @classmethod
    def load(cls, width, n, points, triangles, velocity_xy, velocity_element_dofs):
        nx = width * n
        if n <= 0 or points.shape != (2, (nx + 1) * (n + 1)) or triangles.shape != (3, 2 * nx * n):
            raise ValueError("Expected a rectangle with square cells split into triangles")
        vertices = np.rint(n * points).astype(int)
        np.testing.assert_allclose(vertices / n, points, atol=2e-14, rtol=0.)
        x, y = vertices
        if np.any((x < 0) | (x > nx) | (y < 0) | (y > n)):
            raise ValueError("A vertex lies outside the Cartesian grid")
        np.testing.assert_array_equal(np.unique(x + (nx + 1) * y), np.arange((nx + 1) * (n + 1)))
        if triangles.dtype.kind not in "iu" or np.any((triangles < 0) | (triangles >= len(x))):
            raise ValueError("Invalid triangle vertex indices")

        basis = Basis(MeshTri(points, triangles, sort_t=False), ElementTriP2(), intorder=4)
        np.testing.assert_array_equal(basis.element_dofs, velocity_element_dofs)
        np.testing.assert_allclose(basis.doflocs, velocity_xy, atol=2e-14, rtol=0.)
        triangle_vertices = vertices[:, triangles]
        starts = triangle_vertices.min(axis=1)
        offsets = triangle_vertices - starts[:, None, :]
        if np.any(offsets > 1):
            raise ValueError("A triangle extends outside its Cartesian cell")
        corners = offsets[0] + 2 * offsets[1]
        lower = np.any(corners == 1, axis=0)
        cells = np.full((nx, n, 2), -1, dtype=np.int32)
        for half, mask, expected in ((0, lower, [0, 1, 3]), (1, ~lower, [0, 2, 3])):
            order = corners[:, mask]
            expected_corners = np.broadcast_to(np.array(expected)[:, None], order.shape)
            np.testing.assert_array_equal(np.sort(order, axis=0), expected_corners)
            np.testing.assert_array_equal(order, np.broadcast_to(order[:, :1], order.shape))
            cells[starts[0, mask], starts[1, mask], half] = np.flatnonzero(mask)
        if np.any(cells < 0):
            raise ValueError("A Cartesian cell is missing a lower or upper triangle")
        return cls(basis, cells, n, width)

    def identical(self, other):
        return (self.n == other.n and self.width == other.width
                and np.array_equal(self.basis.doflocs, other.basis.doflocs)
                and np.array_equal(self.basis.element_dofs, other.basis.element_dofs))

    def periodic_dofs(self):
        """Recover the solver's x-fast velocity order without duplicate seam values."""
        ix, iy = np.rint((2 * self.n) * self.basis.doflocs).astype(int)
        nx, ny = 2 * self.n * self.width, 2 * self.n
        nodes = np.flatnonzero((ix < nx) & (iy < ny))
        lattice_ids = ix[nodes] + nx * iy[nodes]
        order = np.argsort(lattice_ids)
        np.testing.assert_array_equal(lattice_ids[order], np.arange(nx * ny))
        return nodes[order]


def divisible_steps(duration, dt):
    if not (isfinite(duration) and isfinite(dt) and duration > 0 and dt > 0):
        raise ValueError("Time intervals must be positive and finite")
    count = round(duration / dt)
    if count < 1 or not np.isclose(count * dt, duration, atol=1e-12, rtol=0.):
        raise ValueError("The time interval is not an integer multiple of the time step")
    return count


def is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


@dataclass
class Trajectory:
    directory: Path
    summary: dict
    protocol: dict
    times: np.ndarray
    u: np.ndarray
    v: np.ndarray
    mesh: Mesh

    @classmethod
    def read(cls, directory):
        summary = read_json(directory / "summary.json")
        if summary.get("status") != "completed":
            raise ValueError(f"Expected a completed run in {directory}")
        protocol_path, archive_path = directory / "protocol.json", directory / "trajectory.npz"
        if (digest(archive_path) != summary["trajectory_sha256"]
                or digest(protocol_path) != summary["protocol_sha256"]):
            raise ValueError(f"Archive or protocol hash mismatch in {directory}")
        protocol = read_json(protocol_path)
        settings = protocol["settings"]
        height, width = protocol["domain_rows_columns"]
        n = settings["ny"]
        if (height != 1 or width not in WIDTHS or type(width) is not int or type(n) is not int
                or settings["nx"] != width * n or (settings["Lx"], settings["Ly"]) != (width, height)):
            raise ValueError(f"Inconsistent rectangular domain or mesh in {directory}")
        with np.load(archive_path, allow_pickle=False) as archive:
            times, u, v = (archive[key] for key in ("times", "u", "v"))
            mesh = Mesh.load(width, n, *(archive[key] for key in (
                "mesh_xy", "triangles", "velocity_xy", "velocity_element_dofs",
            )))
            np.testing.assert_array_equal(archive["extent"], [0., width, 0., 1.])
            np.testing.assert_array_equal([archive["nx"], archive["ny"]], [width * n, n])
        if (times.ndim != 1 or len(times) < 2 or times[0] != 0. or not np.isfinite(times).all()
                or np.any(np.diff(times) <= 0.) or summary["saved_frames"] != len(times)
                or u.shape != (len(times), mesh.basis.N) or u.shape != v.shape
                or not np.isfinite(u).all() or not np.isfinite(v).all()):
            raise ValueError(f"Invalid saved times, frame count, or velocity fields in {directory}")
        run = cls(directory, summary, protocol, times, u, v, mesh)
        run.validate()
        return run

    def validate(self):
        protocol, settings = self.protocol, self.protocol["settings"]
        family = protocol["family"]
        if family not in FEM_FAMILIES + REDUCED_FAMILIES:
            raise ValueError(f"Unrecognized solver family in {self.directory}")
        steps = divisible_steps(settings["T"], settings["dt"])
        save_steps = divisible_steps(settings["save_dt"], settings["dt"])
        if protocol["steps"] != steps or steps % save_steps:
            raise ValueError(f"Inconsistent time-step schedule in {self.directory}")
        expected_times = np.arange(steps // save_steps + 1) * settings["save_dt"]
        np.testing.assert_allclose(self.times, expected_times, atol=1e-12, rtol=0., err_msg=str(self.directory))

        stride = settings["temporal_stride"]
        if type(stride) is not int or stride < 1 or (family in FEM_FAMILIES and stride != 1):
            raise ValueError(f"Invalid convection stride in {self.directory}")
        expected = steps if family in FEM_FAMILIES else min(stride, steps) + (steps - 1) // stride
        if protocol["convection_evaluations_planned"] != expected or self.summary["convection_evaluation_count"] != expected:
            raise ValueError(f"Unexpected convection evaluation count in {self.directory}")
        if family in REDUCED_FAMILIES and not all(
                is_digest(protocol.get(key)) for key in ("basis_sha256", "fit_manifest_sha256")):
            raise ValueError(f"Missing basis or fit-manifest fingerprint in {self.directory}")
        sources = protocol["source_sha256"]
        if not sources or not all(is_digest(value) for value in sources.values()):
            raise ValueError(f"Missing solver source fingerprints in {self.directory}")

        nodes = self.mesh.periodic_dofs()
        initial = np.stack((self.u[0, nodes], self.v[0, nodes]))
        if (initial.size != protocol["full_velocity_coordinates"]
                or sha256(initial.tobytes()).hexdigest() != protocol["initial_velocity_sha256"]):
            raise ValueError(f"Projected initial velocity hash differs in {self.directory}")
        if (not isfinite(self.online_seconds) or self.online_seconds <= 0.
                or not isfinite(self.summary["setup_seconds"]) or self.summary["setup_seconds"] < 0.):
            raise ValueError(f"Invalid measured runtime in {self.directory}")
        if (not protocol["thread_environment"] or
                any(str(value) != "1" for value in protocol["thread_environment"].values()) or
                any(pool["num_threads"] != 1 for pool in protocol["thread_pools"])):
            raise ValueError(f"Expected one-threaded timing in {self.directory}")

    @property
    def online_seconds(self):
        return self.summary["online_seconds"]

    def report(self):
        settings = self.protocol["settings"]
        record = {
            "directory": str(self.directory),
            "family": self.protocol["family"],
            "mesh_rows_columns": [self.mesh.n, self.mesh.width * self.mesh.n],
            "dt": settings["dt"],
            "temporal_stride": settings["temporal_stride"],
            "online_seconds": self.online_seconds,
            "setup_seconds": self.summary["setup_seconds"],
            "convection_evaluations": self.summary["convection_evaluation_count"],
            "protocol_sha256": self.summary["protocol_sha256"],
            "trajectory_sha256": self.summary["trajectory_sha256"],
            "initial_velocity_sha256": self.protocol["initial_velocity_sha256"],
        }
        if record["family"] in REDUCED_FAMILIES:
            for key in ("m", "learned_coordinates", "analytic_coordinates"):
                record[key] = settings[key]
            for key in ("basis_sha256", "fit_manifest_sha256"):
                record[key] = self.protocol[key]
        return record


@dataclass
class Operators:
    mass: sparse.csr_matrix
    xx: sparse.csr_matrix
    xy: sparse.csr_matrix
    yx: sparse.csr_matrix
    yy: sparse.csr_matrix

    @classmethod
    def native(cls, mesh):
        def deriv(i, j):
            return asm(BilinearForm(lambda u, v, _: v.grad[i]*u.grad[j]), mesh.basis).tocsr()

        xy = deriv(0, 1)
        return cls(asm(mass, mesh.basis).tocsr(), deriv(0, 0), xy, xy.T.tocsr(), deriv(1, 1))

    def inner(self, u, v, U, V):
        def contract(left, matrix, right):
            return np.einsum("ij,ji->i", left, matrix @ right.T)

        velocity = contract(u, self.mass, U) + contract(v, self.mass, V)
        curl = (contract(v, self.xx, V) - contract(v, self.xy, U)
                - contract(u, self.yx, V) + contract(u, self.yy, U))
        return np.column_stack((velocity, curl))


def clip(polygon, offset, sign):
    """Clip by one of the two closed halfplanes adjoining y - x = offset."""
    if not polygon:
        return []
    result = []
    current = polygon[-1]
    distance = (current[1] - current[0] - offset)*sign
    for following in polygon:
        next_distance = (following[1] - following[0] - offset)*sign
        if (distance > 0.) != (next_distance > 0.):
            fraction = distance / (distance - next_distance)
            result.append(tuple(a + fraction*(b-a) for a, b in zip(current, following, strict=True)))
        if next_distance <= 0.:
            result.append(following)
        current, distance = following, next_distance
    return result


def overlay_template(a, b):
    """Exact cell intersections in one square belonging to both lattices."""
    size = lcm(a, b)
    left_step, right_step = size//a, size//b
    breaks = sorted(set(range(0, size+1, left_step)) | set(range(0, size+1, right_step)))
    triangles, left, right = [], [], []
    intervals = list(zip(breaks, breaks[1:]))
    for x0, x1 in intervals:
        i, I = x0//left_step, x0//right_step
        for y0, y1 in intervals:
            j, J = y0//left_step, y0//right_step
            rectangle = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            for h, hsign in enumerate((1, -1)):
                left_poly = clip(rectangle, (j-i)*left_step, hsign)
                for H, Hsign in enumerate((1, -1)):
                    polygon = clip(left_poly, (J-I)*right_step, Hsign)
                    for q, r in zip(polygon[1:], polygon[2:]):
                        p = polygon[0]
                        if (q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0]) > 0.:
                            triangles.append((p, q, r))
                            left.append((i, j, h))
                            right.append((I, J, H))
    return np.asarray(triangles)/size, np.asarray(left), np.asarray(right)


def local_functions(mesh, elements, points):
    basis = mesh.basis
    ref = basis.mapping.invF(points, tind=elements)
    local = [basis.elem.gbasis(basis.mapping, ref, k, tind=elements)[0] for k in range(basis.Nbfun)]
    values = np.stack([np.asarray(field) for field in local], axis=-1)
    dx = np.stack([field.grad[0] for field in local], axis=-1)
    dy = np.stack([field.grad[1] for field in local], axis=-1)
    return values, dx, dy


def common_operators(left, right):
    """Integrate P2 products and curl products across both source triangulations."""
    tiles = gcd(left.n, right.n)
    a, b = left.n//tiles, right.n//tiles
    vertices, left_triples, right_triples = overlay_template(a, b)
    vertices /= tiles
    first, second = vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]
    jac = first[:, 0]*second[:, 1] - first[:, 1]*second[:, 0]
    quad, weights = get_quadrature_tri(4)
    points = vertices[:, 0, :, None] + first[:, :, None]*quad[0] + second[:, :, None]*quad[1]
    points = np.moveaxis(points, 1, 0)
    np.testing.assert_allclose(jac.sum()*tiles**2/2, 1., atol=5e-14, rtol=0.)
    quadrature_weights = jac[:, None]*weights
    offset_x, offset_y = np.indices((left.width*tiles, tiles)).reshape(2, -1)

    def local_data(mesh, triples, count):
        i, j, h = triples.T
        elements = mesh.cells[i, j, h]
        repeated = mesh.cells[i + count*offset_x[:, None], j + count*offset_y[:, None], h]
        return mesh.basis.element_dofs.T[repeated], local_functions(mesh, elements, points)

    left_dofs, (phi, x, y) = local_data(left, left_triples, a)
    right_dofs, (Phi, X, Y) = local_data(right, right_triples, b)
    shape = (*left_dofs.shape, right_dofs.shape[-1])
    rows = np.broadcast_to(left_dofs[..., :, None], shape).ravel()
    cols = np.broadcast_to(right_dofs[..., None, :], shape).ravel()

    def assemble(f, g):
        values = np.einsum("tqi,tq,tqj->tij", f, quadrature_weights, g)
        values = np.tile(values.ravel(), len(offset_x))
        return sparse.coo_matrix((values, (rows, cols)), shape=(left.basis.N, right.basis.N)).tocsr()

    return Operators(assemble(phi, Phi), assemble(x, X), assemble(x, Y), assemble(y, X), assemble(y, Y))


def products(operators, u, v, U, V):
    """Limit the memory used by sparse-matrix products over many stored fields."""
    return np.concatenate([operators.inner(u[i:i+4], v[i:i+4], U[i:i+4], V[i:i+4])
                           for i in range(0, len(u), 4)], axis=0)


def energy(operators, run):
    return products(operators, run.u, run.v, run.u, run.v)


def error_squared(left_energy, right_energy, cross):
    squared = left_energy + right_energy - 2.*cross
    if np.any(squared < -2e-12*np.maximum(left_energy, right_energy)):
        raise ArithmeticError("Cross-mesh energy produced a materially negative squared error")
    return np.maximum(squared, 0.)


def metrics(times, squared_error, reference_energy):
    if np.any(reference_energy <= 0.) or not np.isfinite(reference_energy).all():
        raise ValueError("Cannot normalize by a zero or nonfinite reference norm")
    if not np.isfinite(squared_error).all():
        raise ValueError("Nonfinite error norm")
    pooled = np.sqrt(trapezoid(squared_error, x=times, axis=0) / trapezoid(reference_energy, x=times, axis=0))
    by_time = np.sqrt(squared_error / reference_energy)
    result = {}
    for index, field in enumerate(FIELDS):
        series = by_time[:, index]
        peak = int(np.argmax(squared_error[:, index]))
        relative_peak = int(np.argmax(series))
        result[field] = {
            "space_time_relative_l2": float(pooled[index]),
            "initial_relative_l2": float(series[0]),
            "final_relative_l2": float(series[-1]),
            "maximum_relative_l2": float(series[relative_peak]),
            "time_of_maximum_relative_l2": float(times[relative_peak]),
            "relative_l2_by_frame": series.tolist(),
            "global_normalized_maximum": float(
                np.sqrt(squared_error[peak, index] / reference_energy[:, index].max())),
            "global_normalized_maximum_time": float(times[peak]),
        }
    return result


class Evaluation:
    def __init__(self, reference):
        self.reference = reference
        self.native = Operators.native(reference.mesh)
        self.energy = energy(self.native, reference)
        self.candidate_mesh = None
        self.candidate_native = None
        self.mixed = None

    def measure(self, run):
        ref = self.reference
        if run.mesh.identical(ref.mesh):
            errors = []
            for i in range(0, len(run.times), 4):
                window = slice(i, i + 4)
                u, v = run.u[window] - ref.u[window], run.v[window] - ref.v[window]
                errors.append(self.native.inner(u, v, u, v))
            squared = np.maximum(np.concatenate(errors, axis=0), 0.)
        else:
            if self.candidate_mesh is None or not run.mesh.identical(self.candidate_mesh):
                # Keep only the previous candidate's operators to bound sweep memory.
                self.candidate_mesh = run.mesh
                self.candidate_native = None
                self.mixed = None
                self.candidate_native = Operators.native(run.mesh)
                self.mixed = common_operators(run.mesh, ref.mesh)
            cross = products(self.mixed, run.u, run.v, ref.u, ref.v)
            squared = error_squared(energy(self.candidate_native, run), self.energy, cross)
        return metrics(ref.times, squared, self.energy)


def timing_environment(protocol):
    pool_keys = ("user_api", "internal_api", "version", "threading_layer", "architecture")
    pools = [{key: pool.get(key) for key in pool_keys} for pool in protocol["thread_pools"]]
    pools.sort(key=lambda pool: tuple(str(pool[key]) for key in pool_keys))
    versions = {key: protocol.get(key) for key in ("platform", "python", "numpy", "scipy", "scikit_fem")}
    return {**versions, "thread_environment": protocol["thread_environment"], "thread_pools": pools}


def verify_comparable(reference, candidate):
    ref, run = reference.protocol, candidate.protocol
    if candidate.mesh.width != reference.mesh.width:
        raise ValueError(f"Different periodic domain in {candidate.directory}")
    settings, ref_settings = run["settings"], ref["settings"]
    for key in (*PHYSICS, "T", "save_dt", "convection"):
        if settings.get(key) != ref_settings.get(key):
            raise ValueError(f"Inconsistent {key} in {candidate.directory}")
    for key in ("method", "source_sha256"):
        if run[key] != ref[key]:
            raise ValueError(f"Inconsistent {key} in {candidate.directory}")
    np.testing.assert_allclose(candidate.times, reference.times, atol=1e-12, rtol=0.,
                               err_msg=f"Inconsistent saved times in {candidate.directory}")
    if candidate.mesh.identical(reference.mesh):
        for field in ("u", "v"):
            np.testing.assert_allclose(getattr(candidate, field)[0], getattr(reference, field)[0],
                                       atol=2e-12, rtol=0.,
                                       err_msg=f"Different initial velocity in {candidate.directory}")


def compare(reference_dir, candidate_dirs):
    reference = Trajectory.read(reference_dir)
    if reference.protocol["family"] not in FEM_FAMILIES:
        raise ValueError("Reference must be a completed full FEM run")
    evaluation = Evaluation(reference)
    environment = timing_environment(reference.protocol)
    candidates = []
    for directory in candidate_dirs:
        candidate = Trajectory.read(directory)
        verify_comparable(reference, candidate)
        timing_matches = (environment == timing_environment(candidate.protocol)
                          and reference.protocol["settings"].get("velocity_only", False)
                          == candidate.protocol["settings"].get("velocity_only", False))
        candidates.append({
            **candidate.report(),
            "speedup": reference.online_seconds / candidate.online_seconds if timing_matches else None,
            "timing_protocol_matches": timing_matches,
            "timing_environment": timing_environment(candidate.protocol),
            "velocity_only": candidate.protocol["settings"].get("velocity_only", False),
            "errors": evaluation.measure(candidate),
        })
        del candidate
    return {
        "domain_rows_columns": reference.protocol["domain_rows_columns"],
        "saved_times": reference.times.tolist(),
        "speedup_definition": "reference online_seconds / candidate online_seconds",
        "reference": {
            **reference.report(),
            "timing_environment": environment,
            "velocity_only": reference.protocol["settings"].get("velocity_only", False),
        },
        "candidates": candidates,
    }


def manufactured_check():
    def make_mesh(width, n):
        mesh = MeshTri.init_tensor(np.arange(width * n + 1) / n, np.arange(n + 1) / n)
        basis = Basis(mesh, ElementTriP2(), intorder=4)
        return Mesh.load(width, n, mesh.p, mesh.t, basis.doflocs, basis.element_dofs)

    for width in WIDTHS:
        left, right = make_mesh(width, 6), make_mesh(width, 10)
        mixed = common_operators(left, right)
        native = Operators.native(left)
        x, y = left.basis.doflocs
        X, Y = right.basis.doflocs

        def smooth(x_values, y_values):
            s = x_values / width
            return (s + y_values**2)[None], (s**2 + s*y_values)[None]

        a, b = 2/width, 1/width - 2
        exact = [[width*(1/3 + 1/3 + 1/5 + 1/5 + 1/4 + 1/9), width*((a*a + b*b)/3 + a*b/2)]]
        u, v = smooth(x, y)
        np.testing.assert_allclose(native.inner(u, v, u, v), exact, atol=2e-12, rtol=2e-13)
        np.testing.assert_allclose(mixed.inner(u, v, *smooth(X, Y)), exact, atol=2e-12, rtol=2e-13)

        # Continuous piecewise fields with vorticity jumps on different diagonal
        # edges. Integration using either original mesh alone misses one jump.
        a, b = 1/6, 1/10
        high = width - a
        low = max(0., high - 1.)
        v_left, v_right = np.maximum(x - y - a, 0.), np.maximum(X - Y - b, 0.)
        exact = [[(high**4 - low**4)/12 + (a - b)*(high**3 - low**3)/6, (high**2 - low**2)/2]]
        np.testing.assert_allclose(
            mixed.inner(np.zeros_like(x)[None], v_left[None], np.zeros_like(X)[None], v_right[None]),
            exact, atol=4e-12, rtol=3e-13,
        )

    times = np.array([0., .25, 1.])
    error = np.array([[0., 0.], [4., 4.], [9., 9.]])
    reference = np.array([[1., 4.], [4., 16.], [9., 36.]])
    scored = metrics(times, error, reference)
    np.testing.assert_allclose([scored[key]["space_time_relative_l2"] for key in FIELDS],
                               np.sqrt(5.375 / np.array([5.5, 22.])), atol=1e-14)
    np.testing.assert_allclose([scored[key]["global_normalized_maximum"] for key in FIELDS], [1., .5], atol=1e-14)
    print("Verified native and common-refinement P2 norms at widths 1, 2, 4, and 8 and space–time weighting.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="Completed full FEM run directory")
    parser.add_argument("--candidate", type=Path, action="append", help="Completed run directory, repeatable")
    parser.add_argument("--output", type=Path, help="New JSON score report")
    parser.add_argument("--self-check", action="store_true", help="Verify quadrature and time metrics analytically")
    args = parser.parse_args()
    if args.self_check:
        if args.reference or args.candidate or args.output:
            parser.error("--self-check takes no run directories or output")
        with threadpool_limits(1):
            manufactured_check()
        return
    if not (args.reference and args.candidate and args.output):
        parser.error("Supply --reference, at least one --candidate, and --output")
    if args.output.exists():
        parser.error(f"Choose a new score output: {args.output}")
    with threadpool_limits(1):
        result = compare(args.reference, args.candidate)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Scored {len(result['candidates'])} runs in {args.output}")


if __name__ == "__main__":
    main()
