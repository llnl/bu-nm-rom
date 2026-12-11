"""Run both symmetric solves in alternate orders and audit exact domain expansion."""

import json
import argparse
import numpy as np
from scipy.sparse.linalg import norm
from continuum import Mesh, ROOT, execute, train_plate, trial, STEPS
from continuum_tangent import Tangent
from check_continuum import verify, check_independent
from direct_points import kernels


def benchmark(nz):
    g = Mesh(1, 1, nz)
    b, T, drive = trial(g, "pod")
    tangent = Tangent(b, T, drive)
    q = np.random.default_rng(10).normal(size=T.shape[1]) * 1e-4
    strain = 0.0005
    A = T.T @ (b.eval(T @ q + strain * drive)[2] @ T)
    error = norm(A - tangent(q, strain)) / norm(A)
    assert error < 1e-10
    times = {"fem": [], "dd": []}
    for order in (("fem", "dd"), ("dd", "fem")):
        for key in order:
            name = key + str(nz)
            execute(g, "pod" if key == "dd" else False, name)
            times[key].append(
                json.loads((ROOT / (name + ".json")).read_text())["seconds"]
            )
    return dict(
        seconds=times,
        ratio=float(np.median(times["fem"]) / np.median(times["dd"])),
        tangent_difference=float(error),
        fem_unknowns=trial(g, False)[1].shape[1],
        dd_unknowns=T.shape[1],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train",
        action="store_true",
        help="Regenerate the plate training data and POD.",
    )
    parser.add_argument(
        "--full64",
        action="store_true",
        help="Also solve the complete 64-strut domain without mirror reduction.",
    )
    args = parser.parse_args()
    kernels()
    if args.train:
        execute(Mesh(1, 1, 3), False, "training", STEPS[:17])
        train_plate()
    if args.full64:
        execute(Mesh(2, 4, 4), False, "complete64")
    stats = {}
    for shape in [(2, 4, 4), (5, 10, 10)]:
        stats[int(2 * np.prod(shape))] = benchmark(shape[2])
        verify(*shape)
        if shape[2] == 4 and (ROOT / "complete64.npz").exists():
            check_independent()
    (ROOT / "timings.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)
