"""Reuse symmetric degree-five triangle quadrature orbits in RT weak loads."""

from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

from .fast_loads import digest
from .fast_loads_degree5 import DegreeFiveLoads


SOURCE = Path(__file__).with_name("loads_orbit.c")
OPPOSITE = np.array([1, 2, 0])


def compile_orbit_loads(path):
    link = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    architecture = "-mcpu=native" if platform.machine().lower() in ("arm64", "aarch64") else "-march=native"
    subprocess.run(["cc", "-O3", "-std=c11", architecture, "-funsafe-math-optimizations",
                    "-ffp-contract=fast", "-fPIC", link, str(SOURCE), "-o", str(path)], check=True)


def orbit_constants(shapes, weights):
    """Verify and compress the original seven-point interpolation tables."""
    psi = shapes[18:21, :7]
    velocity = shapes[:6, :7]
    centroid = np.flatnonzero(np.ptp(psi, axis=0) < 1e-14)
    if len(centroid) != 1:
        raise ValueError("The degree-five quadrature must have exactly one centroid")
    center = centroid[0]
    b = psi[:, center].mean()
    vertex, edge = b * (2 * b - 1), 4 * b * b
    np.testing.assert_allclose(velocity[:, center], [vertex] * 3 + [edge] * 3, rtol=0, atol=2e-14)
    constants = [[weights[center], b, 0., vertex, 0., edge, 0.]]

    remaining = np.arange(7) != center
    while np.any(remaining):
        first = np.flatnonzero(remaining)[0]
        group = remaining & np.isclose(weights, weights[first], rtol=0, atol=2e-15)
        points = np.flatnonzero(group)
        if len(points) != 3:
            raise ValueError("The degree-five quadrature must have two three-point orbits")
        values = psi[:, points]
        exceptional = np.argmax(np.abs(values - np.median(values, axis=0)), axis=0)
        if not np.array_equal(np.sort(exceptional), np.arange(3)):
            raise ValueError("Each vertex must be distinguished once in every three-point orbit")
        points = points[np.argsort(exceptional)]
        a = np.trace(psi[:, points]) / 3
        b = np.median(psi[:, points])
        vertex = b * (2 * b - 1)
        edge = 4 * a * b
        vertex_delta = a * (2 * a - 1) - vertex
        edge_delta = 4 * b * b - edge

        expected_velocity = np.broadcast_to(np.array([vertex] * 3 + [edge] * 3)[:, None], (6, 3)).copy()
        columns = np.arange(3)
        expected_velocity[columns, columns] += vertex_delta
        expected_velocity[3 + OPPOSITE, columns] += edge_delta
        np.testing.assert_allclose(psi[:, points], b + (a - b) * np.eye(3), rtol=0, atol=2e-14)
        np.testing.assert_allclose(velocity[:, points], expected_velocity, rtol=0, atol=2e-14)
        constants.append([weights[first], b, a - b, vertex, vertex_delta, edge, edge_delta])
        remaining[group] = False
    return np.asarray(constants)


class OrbitLoads(DegreeFiveLoads):
    """Keep the original restriction, quadrature and finite-result checks."""

    def __init__(self, fem, library):
        super().__init__(fem, library)
        self._groups = [(velocity, scalar, orbit_constants(shapes, tables[19, :7]),
                         np.ascontiguousarray(tables[18, :6]))
                        for velocity, scalar, shapes, tables in self._groups]


def install_orbit_loads(fem, library):
    path = Path(library).resolve()
    fem._loads = OrbitLoads(fem, path)
    return {"kernel": "degree5-dunavant-orbit-momentum-loads", "quadrature_points_per_triangle": 7,
            "polynomial_exactness_degree": 5, "source_sha256": digest(SOURCE),
            "wrapper_sha256": digest(Path(__file__)), "library_sha256": digest(path)}
