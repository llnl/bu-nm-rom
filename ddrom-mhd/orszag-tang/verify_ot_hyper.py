"""Verify held-out trajectories, trial tangents, sampled fluxes and matched time steps."""
import argparse
from pathlib import Path
import json
from time import process_time

import numpy as np

from ot_hyper import Config, HyperROM, load_trial
from ot_patches import PatchDecoder
from ot_pod import _curl_features
from ot_windows import PositiveStep, Windows
from run_vortex_tiled import stats
from run_ot_hyper import case_at
from run_ot_pareto import models, summarize, write_csv


def verify(root, out, directory):
    study = json.loads((out/"study.json").read_text())
    if study["summary"] != summarize(study["measurements"], study["tests"]):
        raise ValueError("Inconsistent Pareto summary")
    checks = []
    diagnostics = []
    for row in study["measurements"]:
        if row["family"] == "Athena++" or row["status"] != "ok":
            continue
        i = row["case"]
        name = row["name"]
        with np.load(out/f"{name}_{i:03d}.npz", allow_pickle=False) as data:
            cfg = Config(**json.loads(data["config"].item()))
            z = data["z"]
            origins = data["origins"]
        case = case_at(root, i, cfg.patch)
        m, q0 = case.model, case.frame(0)
        rom = HyperROM(m, q0, cfg, *load_trial(directory, cfg, i))
        np.testing.assert_array_equal(rom.sampler.origins, origins)
        if len(z) != study["frames"]:
            raise ValueError("Incomplete forecast")
        for j, coords in enumerate(z, 1):
            q = rom.decode(coords)
            truth = case.frame(j)
            fields = stats(m, q, truth)
            if fields["min_pressure"] < .04 or fields["min_density"] < .1:
                raise ValueError("Invalid saved snapshot")
            byfield = np.linalg.norm((q-truth).transpose(1, 0, 2, 3).reshape(6, -1), axis=1)
            byfield /= np.linalg.norm(truth.transpose(1, 0, 2, 3).reshape(6, -1), axis=1)
            diagnostics.append(dict(name=name, case=i, time=.01*j, **fields,
                                    **dict(zip(["rho", "mx", "my", "energy", "bx", "by"], byfield))))
        for key in fields:
            np.testing.assert_allclose(fields[key], row[key], rtol=1e-10, atol=1e-12)
        v = np.random.default_rng(512).normal(size=z[-1].shape)
        _, jac = rom.sampled(z[-1], True)
        # Collective modes mix coefficients with very different RMS values.
        # Limit the perturbation in the actual normalized network inputs.
        h = 1.e-5*max(1., np.linalg.norm(z[-1]))/np.linalg.norm(v)
        if rom.graph is not None:
            direction = v if rom.modes is None else rom.coord @ v
            h = min(h, 1.e-4/np.max(abs(direction/rom.graph.scale)))
        fd = (rom.sampled(z[-1]+h*v)-rom.sampled(z[-1]-h*v))/(2*h)
        jv = (jac @ v[..., None])[..., 0]
        error = np.linalg.norm(jv-fd)/np.linalg.norm(jv)
        if not error < 1e-6:
            raise ValueError(f"Bad sampled tangent {error}")
        # Compare one actual fine step at the final ROM state, all sampled cells.
        whole = case_at(root, i).model
        base = whole.from_fom_state(m.to_fom_state(q))
        dt = case.intervals()[0][0]
        rhs = whole.to_fom_state((whole.step(base, dt)-base)/dt)
        expected = np.stack([rhs[:, y:y+4, x:x+4] for y, x in origins])
        rel = np.linalg.norm(expected-rom.sampler.rhs(q, dt))/np.linalg.norm(expected)
        if not rel < 1e-9:
            raise ValueError(f"Sampled VL2 differs from whole mesh by {rel}")
        checks.append(dict(name=name, case=i, tangent=error, sampled_rhs=rel))
    write_csv(out/"snapshots.csv", diagnostics)
    write_csv(out/"verification.csv", checks)
    print(out, len(checks), "forecasts", len(diagnostics), "states. Max relative errors",
          max(c["tangent"] for c in checks), max(c["sampled_rhs"] for c in checks), flush=True)


def schedule_control(root):
    out = root/"hyper/short"
    study = json.loads((out/"study.json").read_text())
    records = []
    for i in study["tests"]:
        case = case_at(root, i, 32)
        schedule = case.intervals()[:1]
        rows = [r for r in study["measurements"] if r["case"] == i]
        base = next(r["cpu"] for r in rows if r["name"] == "Athena++ 512")
        for net in ["linear", "band"]:
            cfg = Config(32, 48, net, 20, 64, 3, 1)
            m, q0 = case.model, case.frame(0)
            rom = HyperROM(m, q0, cfg, *load_trial(root/"hyper/models", cfg, i))
            times = []
            for _ in range(3):
                start = process_time()
                q, _, info, _ = rom.forecast(collect=True, schedule=schedule, subdivisions=0)
                times.append(process_time()-start)
                if info["status"] != "ok" or info["steps"] != len(schedule[0]):
                    raise RuntimeError("Prescribed schedule failed")
            cpu = np.median(times)
            records.append(dict(case=i, network=net, steps=info["steps"], samples=times, cpu=cpu,
                                speedup=base/cpu, **stats(m, q, case.frame(1))))
    write_csv(out/"matched_steps.csv", records)
    for net in ("linear", "band"):
        points = [r for r in records if r["network"] == net]
        print(net, "matched steps", np.sqrt(np.mean([r["relative_error"]**2 for r in points])),
              sum(r["speedup"]*r["cpu"] for r in points)/sum(r["cpu"] for r in points), flush=True)


def stress(root):
    """Test the limiter on independent direct encodings of late native snapshots."""
    records = []
    for p in (8, 16, 32):
        basis, graph = models(root/"pareto/models", p, 20, [11, 60])
        for index in (11, 60):
            case = case_at(root, index, p)
            m, q0 = case.model, case.frame(0)
            decoder = PatchDecoder(m, q0, basis)
            windows = Windows(m, [(0, 0)])
            for j in range(5, 101, 5):
                target = case.frame(j)
                features = _curl_features(m, target-q0).reshape(m.shape[0], -1)
                z = features @ basis.basis[:, :20]
                for net in ("linear", "silu2"):
                    def decode(local):
                        coeff = (graph.lift(local) if net != "linear" else
                                 np.pad(local, ((0, 0), (0, basis.rank-graph.rank))))
                        return decoder.decode_global(coeff.ravel()).reshape(m.shape)

                    guard = PositiveStep(windows)
                    guard.check_initial(q0)
                    raw = decode(z)
                    q, _ = guard.accept(decode, np.zeros_like(z), z, raw)
                    before, after = stats(m, raw, target), stats(m, q, target)
                    if after["min_density"] < .1 or after["min_pressure"] < .04:
                        raise ValueError("Limiter failed")
                    records.append(dict(patch=p, case=index, time=.01*j, network=net,
                                        raw_valid=before["admissible"], raw_error=before["relative_error"],
                                        factor=guard.min_factor, **after))
    write_csv(root/"hyper/positivity.csv", records)
    for net in ("linear", "silu2"):
        rows = [r for r in records if r["network"] == net]
        print(net, "stress", len(rows), "invalid before", sum(not r["raw_valid"] for r in rows),
              "limited", sum(r["factor"] < 1 for r in rows), "valid after",
              sum(r["admissible"] for r in rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    root = parser.parse_args().root
    for kind, directory in (("short", "models"), ("medium", "extended")):
        verify(root, root/"hyper"/kind, root/"hyper"/directory)
    schedule_control(root)
    stress(root)
