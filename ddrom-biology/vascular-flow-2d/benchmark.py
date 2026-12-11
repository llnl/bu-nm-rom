"""Matched benchmark and independent balance checks on the assembled network."""

import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from reduced import Local, Reduced, training_data
from vessels import Element, Full, dofs, forcing, mesh, network, rotation

CONFIG = {"tube": (25, 48), "fork": (55, 105), "bend": (40, 84)}
N, DT, NU, STEPS, SAVE = 16, 0.02, 0.025, 240, 4


def relative(a, b, w):
    return float(np.sqrt(np.sum((a - b) ** 2 * w) / np.sum(b**2 * w)))


def diagnostics(parts, tiles, u):
    """Use reconstructed fields to check divergence, port fluxes and velocity jumps."""
    offset = 0
    fluxes = []
    jumps = []
    ports = {}
    residual = []
    speed = []
    for e, (_, origin, turn) in zip(parts, tiles):
        v = u[:, offset : offset + len(e.mass)]
        offset += len(e.mass)
        residual.append(np.max(abs(e.D @ v.T)))
        rotation_matrix = rotation(turn)
        fluxes.extend((-v @ e.load).T)
        for port in e.grid.ports:
            coords = e.grid.mid[port] @ rotation_matrix.T + origin
            values = v[:, dofs(port)].reshape(len(u), -1, 2) @ rotation_matrix.T
            for pos, vel in zip(coords, values.transpose(1, 0, 2)):
                key = tuple(np.round(pos, 10))
                if key in ports:
                    jumps.append(np.max(abs(ports.pop(key) - vel)))
                else:
                    ports[key] = vel
        speed.append(np.linalg.norm(v.reshape(-1, 2), axis=1).max())
    fluxes = np.array(fluxes)
    splits = np.cumsum([len(e.grid.ports) for e in parts])[:-1]
    net = np.stack([q.sum(axis=0) for q in np.split(fluxes, splits)])
    return dict(
        max_cell_flux_residual=float(max(residual)),
        max_tile_flux_residual=float(np.abs(net).max()),
        max_boundary_flux_residual=float(abs(net.sum(axis=0)).max()),
        max_interface_jump=float(max(jumps)),
        peak_speed=float(max(speed)),
        peak_inflow=float(abs(fluxes[0]).max()),
    )


def main():
    out = Path("runs")
    out.mkdir(exist_ok=True)
    tiles = network()
    els = {k: Element(mesh(k, N), DT, NU) for k in CONFIG}
    t = DT * np.arange(1, STEPS + 1)
    drives = forcing(t)
    start = perf_counter()
    full = Full(els, tiles)
    full_setup = perf_counter() - start
    start = perf_counter()
    models = {}
    for k, (r, s) in CONFIG.items():
        states = training_data(k, N, DT, NU)
        models[k] = Local(els[k], states, r, s)
        print(k, states.shape, flush=True)
    training = perf_counter() - start
    start = perf_counter()
    reduced = Reduced(els, tiles, models)
    reduced_setup = perf_counter() - start
    report = dict(
        n=N,
        dt=DT,
        nu=NU,
        steps=STEPS,
        save=SAVE,
        offline_seconds=training,
        config=CONFIG,
        platform=platform.platform(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        full=dict(setup=full_setup, unknowns=full.size, seconds=[]),
        reduced=dict(setup=reduced_setup, unknowns=reduced.size, seconds=[]),
    )
    jobs = [("full", full), ("reduced", reduced)]
    for _, solver in jobs:
        solver.run(drives[:12], SAVE)
    data = {}
    for rep in range(6):
        for key, solver in jobs[:: 1 if rep % 2 == 0 else -1]:
            start = perf_counter()
            result = solver.run(drives, SAVE)
            report[key]["seconds"].append(perf_counter() - start)
            if key in data:
                for actual, original in zip(result, data[key]):
                    np.testing.assert_allclose(actual, original, rtol=0, atol=1e-11)
            else:
                data[key] = result
            del result
        print(
            rep,
            report["full"]["seconds"][-1],
            report["reduced"]["seconds"][-1],
            flush=True,
        )
    for key, (u, p) in data.items():
        report[key].update(diagnostics(full.parts, tiles, u))
        report[key]["median"] = float(np.median(report[key]["seconds"]))
        assert (
            np.isfinite(p).all() and report[key]["max_boundary_flux_residual"] < 1e-10
        )
        assert (
            report[key]["max_cell_flux_residual"] < 1e-10
            and report[key]["max_interface_jump"] < 1e-12
        )
    U, P = data["full"]
    u, p = data["reduced"]
    area = np.concatenate([e.area for e in full.parts])
    mass = np.concatenate([e.mass * DT for e in full.parts])
    report["errors"] = dict(
        velocity=relative(u, U, mass), pressure=relative(p, P, area)
    )
    report["speedup"] = report["full"]["median"] / report["reduced"]["median"]
    report["triangles"] = len(area)
    report["samples"] = sum(len(m.ids) for m in reduced.parts)
    report["active_local_velocity_entries"] = sum(len(e.free) for e in full.parts)
    report["outlet_flow_errors"] = []
    for j, k in full.openings:
        off = sum(len(e.mass) for e in full.parts[:j])
        e = full.parts[j]

        def q(x):
            return x[:, off : off + len(e.mass)] @ e.load[:, k]

        report["outlet_flow_errors"].append(relative(q(u), q(U), 1.0))
    np.savez(out / "states.npz", U=U, P=P, u=u, p=p, times=t[SAVE - 1 :: SAVE])
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
