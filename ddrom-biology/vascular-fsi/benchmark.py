"""Time identical pulses, then verify wall motion and discrete fluid continuity."""

import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from fsi import Coupled, Full, Material, dofs, elements, network, pressure, single
from training import train

N = 16
DT = 0.02
NU = 0.025
TIMES = DT * np.arange(1, 241)
SAVE = 4
CONFIG = {"tube": (18, 45, 82), "fork": (28, 76, 130), "bend": (18, 55, 100)}
OUT = Path("runs")


def cases():
    layout = network()
    base = [Material() for _ in layout]
    localized = base.copy()
    localized[0] = Material(contrast=2.0)
    mixed = [Material(a) for a in np.linspace(0.85, 2.0, len(layout))]
    return {
        "single": (single(), [Material()]),
        "uniform": (layout, base),
        "localized": (layout, localized),
        "heterogeneous": (layout, mixed),
    }


def relative(x, y, w):
    return float(np.sqrt(np.sum((x - y) ** 2 * w) / np.sum(y**2 * w)))


def norms(model, ref, pred):
    mass = np.concatenate([w.element.mass * model.dt for w in model.parts])
    area = np.concatenate([w.element.area for w in model.parts])
    wall = np.concatenate([w.weights for w in model.parts])
    stress = np.concatenate(model.stress)
    return {
        "velocity": relative(pred[0], ref[0], mass),
        "pressure": relative(pred[1], ref[1], area),
        "displacement": relative(pred[2], ref[2], wall),
        "hoop_stress": relative(pred[2] * stress, ref[2] * stress, wall),
    }


def check(model, data):
    u, p, d = data
    dv = np.diff(d, axis=0, prepend=np.zeros_like(d[:1])) / model.dt
    off = start = 0
    net = np.zeros(len(u))
    storage = net.copy()
    slip = divergence = 0.0
    for wall in model.parts:
        e = wall.element
        field = u[:, off : off + len(e.mass)]
        motion = dv[:, start : start + wall.length]
        ids = dofs(wall.ids)
        slip = max(slip, abs(field[:, ids] - (wall.W[ids] @ motion.T).T).max())
        divergence = max(divergence, abs(e.D @ field.T).max())
        net += field @ e.load.sum(axis=1)
        storage += motion @ wall.flux
        off += len(e.mass)
        start += wall.length
    imbalance = abs(net - storage).max()
    assert max(slip, divergence, imbalance) < 1e-10 and np.isfinite(p).all()
    return {
        "max_wall_slip": float(slip),
        "max_cell_flux_residual": float(divergence),
        "max_storage_residual": float(imbalance),
        "max_wall_motion": float(abs(d).max()),
        "max_storage_rate": float(abs(storage).max()),
    }


def observe(model, data):
    u, _p, d = data
    wall = model.parts[0]
    window = abs(wall.xy[:, 0] - 1.42) < 0.29
    motion = d[:, : wall.length][:, window].mean(axis=1)
    inlet = u[:, : len(wall.element.mass)] @ wall.element.load[:, 0]
    result = {
        "peak_inlet_flow": float(inlet.max()),
        "peak_segment_displacement": float(motion.max()),
    }
    if len(model.parts) > 1:
        # A path from the inlet through the top bend to its left terminal vessel.
        peaks = []
        for j in [0, 2, 4]:
            w = model.parts[j]
            a = sum(x.length for x in model.parts[:j])
            x = w.xy[:, 0]
            probe = abs(x - (x.min() + x.max()) / 2) < 0.18
            trace = d[:, a : a + w.length][:, probe].mean(axis=1)
            peaks.append(float(TIMES[160 + np.argmax(trace[160:])]))
        result["last_cycle_peak_times"] = peaks
    return result


def benchmark(walls, models, layout, mats, repeats):
    data = {}
    jobs = {}
    report = {}
    drive = pressure(TIMES, layout)
    for name, basis in [("full", None), ("reduced", models)]:
        start = perf_counter()
        solver = Coupled(walls, layout, mats, DT, basis)
        report[name] = {
            "setup_seconds": perf_counter() - start,
            "unknowns": solver.size,
            "seconds": [],
        }
        jobs[name] = solver
        solver.run(drive[:12], SAVE)
    for rep in range(repeats):
        for name in ("full", "reduced") if rep % 2 == 0 else ("reduced", "full"):
            start = perf_counter()
            result = jobs[name].run(drive, SAVE)
            report[name]["seconds"].append(perf_counter() - start)
            if rep == 0:
                data[name] = result
            else:
                for x, y in zip(data[name], result):
                    np.testing.assert_allclose(x, y, atol=1e-11, rtol=0)
            del result
        print(
            rep,
            report["full"]["seconds"][-1],
            report["reduced"]["seconds"][-1],
            flush=True,
        )
    all_states = {}
    for name, solver in jobs.items():
        row = report[name]
        row["median"] = float(np.median(row["seconds"]))
        dense = solver.run(drive)
        for x, y in zip(dense, data[name]):
            np.testing.assert_allclose(x[SAVE - 1 :: SAVE], y, atol=1e-11, rtol=0)
        row.update(check(solver, dense))
        row.update(observe(solver, dense))
        all_states[name] = dense
    report["errors"] = norms(jobs["full"], all_states["full"], all_states["reduced"])
    report["speedup"] = report["full"]["median"] / report["reduced"]["median"]
    if len(layout) == 1:
        rigid = Full({"tube": walls["tube"].element}, layout)
        rigid_u = rigid.run(drive)[0]
        report["velocity_change_from_rigid"] = relative(
            all_states["full"][0], rigid_u, walls["tube"].element.mass
        )
    return report, data


def main():
    OUT.mkdir(exist_ok=True)
    walls = elements(N, DT, NU)
    start = perf_counter()
    models = {}
    for k, ranks in CONFIG.items():
        models[k] = train(walls, k, N, DT, NU, ranks)
        print("trained", k, flush=True)
    report = {
        "n": N,
        "dt": DT,
        "steps": len(TIMES),
        "save": SAVE,
        "nu": NU,
        "ranks": CONFIG,
        "training_seconds": perf_counter() - start,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "cases": {},
    }
    for name, (layout, mats) in cases().items():
        print(name, flush=True)
        row, data = benchmark(
            walls, models, layout, mats, 6 if name == "localized" else 2
        )
        report["cases"][name] = row
        print(row["speedup"], row["errors"], flush=True)
        if name in ("localized", "uniform"):
            np.savez(
                OUT / f"{name}.npz",
                U=data["full"][0],
                P=data["full"][1],
                D=data["full"][2],
                u=data["reduced"][0],
                p=data["reduced"][1],
                d=data["reduced"][2],
                times=TIMES[SAVE - 1 :: SAVE],
            )
        (OUT / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
