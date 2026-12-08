"""Matched simulations, timed trajectories and full-mesh error measurements."""
import argparse
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import scipy
from sheet import Sheet, S, SPRING, edges, fibers, gradients, run, tri
from train import snapshots, basis, cubature


def rel(a, b):
    return float(np.linalg.norm(b-a)/np.linalg.norm(a))


def fields(u, m):
    F = gradients(u)
    a, b = fibers(m.xy)
    strain = np.hypot(F[..., 0]*a+F[..., 1]*b, F[..., 2]*a+F[..., 3]*b)-1
    det = F[..., 0]*F[..., 3]-F[..., 1]*F[..., 2]
    return strain, float(det.min())


def reaction(u, n):
    # Total horizontal force exerted by the springs on the right edge.
    dx = u[n-1::n, edges[1], 0]
    return -SPRING*np.sum(dx[:, :-1]+dx[:, 1:])/(2*n*S)


def validate(states, model):
    n = model.n
    a = states.reshape(len(states), n, n, -1, 2)
    np.testing.assert_allclose(a[:, :, :-1, edges[1]], a[:, :, 1:, edges[3]], atol=1e-11, rtol=0)
    np.testing.assert_allclose(a[:, :-1, :, edges[2]], a[:, 1:, :, edges[0]], atol=1e-11, rtol=0)
    assert abs(a[:, :, 0, edges[3]]).max() < 1e-11
    strain, det = zip(*(fields(u, model) for u in states))
    assert min(det) > 0
    return np.array(strain), min(det), np.array([reaction(u, n) for u in states])


def main(n=30, frames=41, repeats=3):
    if min(n, frames, repeats) < 1 or frames < 3:
        raise ValueError("Use positive patch/repeat counts and at least three frames.")
    out = Path("runs")
    out.mkdir(exist_ok=True)
    phases = np.linspace(-.30, 1.30, frames)
    k, r = 4, 8
    t0 = perf_counter()
    U, P = snapshots()
    T = basis(U, k, r)
    rule = cubature(T, P, 40)
    report = dict(n=n, frames=frames, repeats=repeats, training_seconds=perf_counter()-t0,
                  training_snapshots=len(U), edge_modes=k, interior_modes=r,
                  platform=platform.platform(), python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__)
    models, data, results = {}, {}, {}
    for name, args in [('full', ()), ('dd', (T, k)), ('sampled', (T, k, rule))]:
        t0 = perf_counter()
        m = models[name] = Sheet(n, *args)
        results[name] = dict(setup_seconds=perf_counter()-t0, free_dofs=int(m.nd-len(m.fixed)),
                             factored_dofs=len(m.free), points=n*n*len(m.points), seconds=[])
        print(name, results[name], flush=True)
        run(m, [0.25])  # warm up; each timed run still starts from zero
    names = list(models)
    for i in range(repeats):
        for name in names[i % 3:]+names[:i % 3]:
            values, rec, t = run(models[name], phases)
            print(i, name, round(t, 4), flush=True)
            rec = np.asarray(rec)
            if name in data:
                for u, v in zip(data[name], values):
                    assert np.max(abs(u-v)) < 1e-9
            else:
                data[name] = np.array(values)
            results[name]["seconds"].append(t)
            results[name].update(iterations=int(rec[:, 0].sum()), max_residual=float(rec[:, 1].max()))
    # Lumped P1 mass weights. Every triangle has the same area.
    w = np.sqrt(np.bincount(tri.ravel()))[:, None]
    for name, u in data.items():
        row = results[name]
        row["median_seconds"] = float(np.median(row["seconds"]))
        row["speedup"] = results["full"]["median_seconds"]/row["median_seconds"]
        strain, row["min_det"], force = validate(u, models[name])
        row["reaction"] = force.tolist()
        if name == "full":
            ref, ref_strain, ref_force = u, strain, force
        else:
            row.update(displacement=rel(ref*w, u*w), fiber_strain=rel(ref_strain, strain),
                       reaction_error=rel(ref_force, force),
                       peak_reaction_error=rel(np.max(abs(ref_force)), np.max(abs(force))),
                       max_point_error_over_peak=float(np.linalg.norm(u-ref, axis=-1).max()/
                                                       np.linalg.norm(ref, axis=-1).max()))
        print(name, {k:v for k,v in row.items() if k!='reaction'}, flush=True)
    report["models"] = results
    np.savez(out/"states.npz", phases=phases, **data)
    np.savez(out/"fit.npz", T=T, ids=rule[0], weights=rule[1])
    (out/"results.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--frames", type=int, default=41)
    p.add_argument("--repeats", type=int, default=3)
    main(**vars(p.parse_args()))
