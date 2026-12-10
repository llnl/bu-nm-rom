"""Compare the nonlinear reference with the undeformed stiffness prediction."""

import json
import numpy as np
from model import Cell, Geometry, Model, OUT


def compare():
    tests = json.loads((OUT / "benchmark.json").read_text())["tests"]
    n = max(map(int, tests))
    result = tests[str(n)]
    c = Cell()
    g = Geometry(n, c)
    m = Model(g, c)
    ref = np.load(OUT / f"fields_{n}.npz")["full"][-1]
    u = np.zeros_like(ref)
    u[m.fixed] = ref[m.fixed]
    u[m.free] = m.lu(-(m.coupling @ u[m.fixed]))
    force = m.project(u[g.ids] @ c.k)
    load = -force[3 * g.top + 2].sum()
    nonlinear = result["steps"]["full"][-1]["force_N"]
    data = dict(
        cells_per_side=n,
        linear_max_x_mm=float(u[::3].max() * 1000),
        nonlinear_max_x_mm=float(ref[::3].max() * 1000),
        linear_force_N=float(load),
        nonlinear_force_N=nonlinear,
        relative_force_difference=float(abs(load / nonlinear - 1)),
        relative_displacement_difference=float(
            np.linalg.norm(u - ref) / np.linalg.norm(ref)
        ),
    )
    print(data)
    (OUT / "linear_comparison.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    compare()
