"""Independent local follow-up to the archived Sod timing campaign."""

import csv
from hashlib import sha256
import json
import platform
from time import perf_counter

import numba
import numpy as np
from threadpoolctl import threadpool_limits

from autoencoder import Gate
from benchmark import relative_l1
from compare_sod_references import FIELDS, archived_models, eligible_fronts, write_table
from continuous_elements import (
    BatchedCellPOD,
    BatchedDG0,
    BatchedLinearDG,
    CellAverageGate,
    ContinuousGate,
    ContinuousPOD,
)
from pareto_elements import CommonOutput, ModalPOD
from pareto_sod import METHODS, OUT, step_counts
from shock_tube import conserved, exact, primitive
from sod_elements import rollout
from tune_autoencoder import SCALES, gate_from
from verify_sod_recovery import check_recovery
from visualize_pareto import render_fronts


def tuned_gate(size, rank, selection, weights):
    geometry = next(g for g in selection["geometries"]
                    if (g["size"], g["latent_per_field"]) == (size, rank))
    spec = geometry["models"]["selected"]
    activation = spec["spec"]["activation"]
    gate = gate_from(weights, spec["key"], activation)
    calibrated = Gate(gate.hidden, gate.bias, gate.output, gate.offset + spec["logit_bias"], activation)
    return calibrated, spec


def new_cases(n):
    selection = json.loads((OUT / "ae-tuning-selection.json").read_text())
    cases = []

    def add(model, family, variant, blocks, size, rank, steps, trace=1.0):
        for count in sorted(set(steps)):
            name = f"{family}-{variant}-e{blocks}-s{size}-k{rank}-f{trace:.5f}-t{count}"
            cases.append((model, dict(id=name, method=family, variant=variant, elements=blocks,
                                      fit_cells=size, coordinates_per_field=rank, steps=count,
                                      trace_fraction=trace, campaign="new")))

    with np.load(OUT / "pareto-weights.npz") as pod, np.load(OUT / "ae-tuning-weights.npz") as weights:
        # Isolate rank at fixed native mesh, exact interior integration and common step count.
        for size in (4, 8):
            blocks = 256 // size
            for rank in (1, 2, 3):
                m = ModalPOD(256, pod[f"targeted64_s{size}_basis"][:, :rank])
                add(CommonOutput(m, n), "POD", "cell-average", blocks, size, rank, [160, 320])
            for rank in (1, 2):
                gate, info = tuned_gate(size, rank, selection, weights)
                m = CellAverageGate(256, size, SCALES, gate, rank, steepness=info["spec"]["steepness"])
                m.threshold = info["threshold"]
                add(CommonOutput(m, n), "AE", "cell-average", blocks, size, rank, [160, 320])

        # Change the interface treatment independently of the decoder. Blending toward
        # the element mean introduces controlled numerical dissipation on the fine-DG panel.
        for blocks in (16, 32, 64, 128, 256, 512, 1024, 2048):
            counts = step_counts(blocks, (0.55, 0.8, 1.1, 1.6))
            if blocks <= 64:
                counts = sorted(set(counts) | {40, 80})
            strengths = (0.0, 0.5, 1.0, 2.0) if 128 <= blocks <= 1024 else (0.0,)
            for strength in strengths:
                trace = 1.0 - strength * blocks / n
                # Give polynomial coarse DG the same closure and timestep options.
                dg = BatchedLinearDG(blocks, n)
                dg.trace_fraction = trace
                add(dg, "DG", "polynomial", blocks, 0, 2, counts, trace)
                for size in (4, 8):
                    if blocks * size > n:
                        continue
                    model = ContinuousPOD(blocks * size, pod[f"original16_s{size}_mode"],
                                          output_cells=n)
                    model.trace_fraction = trace
                    add(model, "POD", "continuous-output", blocks, size, 2, counts, trace)
            for size in (2, 4):
                if blocks * size > n:
                    continue
                gate, info = tuned_gate(size, 1, selection, weights)
                for strength in strengths:
                    trace = 1.0 - strength * blocks / n
                    # The learned gate is shared across bins. Integrate the same
                    # continuous decoder on each of the requested output bins.
                    model = ContinuousGate(n, n // blocks, SCALES, gate, steepness=info["spec"]["steepness"])
                    model.threshold = info["threshold"]
                    model.trace_fraction = trace
                    add(model, "AE", "continuous-output", blocks, size, 1, counts, trace)

        # Low-cost edge: decode on each model's native mesh, then expand cell
        # averages to the common output. Include both DG orders on the same grids.
        for blocks in (8, 16, 32, 64):
            steps = step_counts(blocks, (0.55, 1.1, 1.6))
            dg = BatchedDG0(blocks, contact=True)
            add(CommonOutput(dg, n), "DG", "cell-constant", blocks, 0, 1, steps)
            for size in (4, 8):
                cells = blocks * size
                dg = BatchedLinearDG(blocks, cells)
                add(CommonOutput(dg, n), "DG", "bin-output", blocks, size, 2, steps)
                model = ContinuousPOD(cells, pod[f"original16_s{size}_mode"])
                add(CommonOutput(model, n), "POD", "bin-output", blocks, size, 2, steps)
                gate, info = tuned_gate(size, 1, selection, weights)
                model = ContinuousGate(cells, size, SCALES, gate,
                                       steepness=info["spec"]["steepness"])
                model.threshold = info["threshold"]
                add(CommonOutput(model, n), "AE", "bin-output", blocks, size, 1, steps)

        # Retain the native fine-DG face law inside reduced patches. Compare
        # exact integration with its one-face hyper-reduced counterpart.
        for size in (4, 8, 16):
            blocks = n // size
            counts = step_counts(blocks, (0.8, 1.1, 1.6))
            for samples in (size - 1, 1):
                mode = pod[f"original16_s{size}_mode"]
                model = BatchedCellPOD(n, mode, samples=samples, contact=True)
                add(model, "POD", f"cell-flux-{samples}", blocks, size, 2, counts)

        # High-accuracy edge: transfer the fitted shape to a narrower physical
        # interval. At 2048 elements rank two has as many DOFs as fine DG(0).
        blocks = n // 2
        for trace in (1.0, 0.875, 0.75, 0.5):
            counts = step_counts(blocks, (0.55, 0.8, 1.1))
            if trace != 1.0:
                dg = BatchedLinearDG(blocks, n)
                dg.trace_fraction = trace
                add(dg, "DG", "polynomial", blocks, 0, 2, counts, trace)
            for size in (4, 8):
                model = ContinuousPOD(blocks * size, pod[f"original16_s{size}_mode"],
                                      output_cells=n)
                model.trace_fraction = trace
                add(model, "POD", "transferred", blocks, size, 2, counts, trace)
            if trace != 1.0:
                gate, info = tuned_gate(2, 1, selection, weights)
                model = ContinuousGate(n, 2, SCALES, gate, steepness=info["spec"]["steepness"])
                model.threshold = info["threshold"]
                model.trace_fraction = trace
                add(model, "AE", "continuous-output", blocks, 2, 1, counts, trace)
    return cases


def run(*, extra_cases=None, solve=rollout, stem="sod-local", repeats=7, seed=41027,
        title="Sod shock tube   ·   recovery and interface sweep"):
    check_recovery()
    archive = json.loads((OUT / "ae-tuning-pareto.json").read_text())
    n, frames, end = archive["common_cells"], archive["times"], archive["end_time"]
    models = archived_models()
    baseline = archive["baseline_id"]
    cases = []
    for row in archive["configurations"]:
        if row["method"] not in METHODS or "seconds" not in row:
            continue
        if row["method"] == "DG" and row["native_cells"] >= n and row["id"] != baseline:
            continue
        # Keep configuration identity but discard all archived timing/accuracy measurements.
        settings = {k: row[k] for k in ("id", "method", "steps", "native_cells", "block_size",
                                        "model_key", "submeans", "variant") if k in row}
        settings["campaign"] = "archived"
        cases.append((models[row["id"]], settings))
    cases.extend(new_cases(n))
    if extra_cases is not None:
        cases.extend(extra_cases(n))
    assert len({r["id"] for _, r in cases}) == len(cases)

    x = (np.arange(n) + 0.5) / n
    initial = conserved(exact(x, 0))
    times = np.linspace(0, end, frames)
    analytic = exact(x, end)
    base_row = next(row for _, row in cases if row["id"] == baseline)
    _, q, _ = solve(models[baseline], initial, base_row["steps"], frames, end)
    fine = primitive(q[-1])
    del q
    with (OUT / "sod-reference-points.csv").open() as stream:
        historical = {row["id"]: row for row in csv.DictReader(stream)}
    valid = []
    original = {row["id"]: row for row in archive["configurations"]}
    for model, row in cases:
        try:
            t, q, balance = solve(model, initial, row["steps"], frames, end)
            np.testing.assert_allclose(t, times, rtol=0, atol=1e-14)
            row["max_abs_balance"] = float(np.max(np.abs(balance)))
            if not row["max_abs_balance"] < 1e-10:
                raise FloatingPointError("Conservation check failed")
            field = primitive(q[-1])
            for key, ref in (("exact", analytic), ("fine", fine)):
                error = relative_l1(field, ref)
                row[key + "_fields"] = dict(zip(FIELDS, error.tolist(), strict=True))
                row[key + "_mean"] = float(error.mean())
                if row["campaign"] == "archived":
                    if key == "exact":
                        expected = [original[row["id"]]["error"][field] for field in FIELDS]
                    else:
                        expected = [float(historical[row["id"]]["fine_" + field]) for field in FIELDS]
                    np.testing.assert_allclose(error, expected, rtol=1e-6, atol=1e-11,
                                               err_msg=row["id"])
            row["unknowns"] = model.encode(initial).size
            row["timings"] = []
            valid.append((model, row))
            del q
        except ValueError as exc:
            if row["campaign"] == "archived" or str(exc) not in {
                "Inadmissible group mean", "Inadmissible updated group mean",
                "Inadmissible Euler density", "Inadmissible Euler trace",
            }:
                raise
            row["rejected"] = str(exc)
        except (FloatingPointError, ZeroDivisionError, OverflowError) as exc:
            if row["campaign"] == "archived":
                raise
            row["rejected"] = str(exc)
    print(f"Screened {len(cases)} configurations, {len(valid)} admissible", flush=True)
    rng = np.random.default_rng(seed)
    for repeat in range(repeats):
        for index in rng.permutation(len(valid)):
            model, row = valid[index]
            start = perf_counter()
            output = solve(model, initial, row["steps"], frames, end)
            row["timings"].append(perf_counter() - start)
            del output
        print(f"Finished timing pass {repeat + 1}/{repeats}", flush=True)

    for _, row in valid:
        row["seconds"] = float(np.median(row["timings"]))
        row["q25_seconds"], row["q75_seconds"] = np.percentile(row["timings"], [25, 75]).tolist()
    columns = ("id", "method", "campaign", "seconds", "speedup", "q25_seconds",
               "q75_seconds", "exact_mean", "fine_mean")
    points = []
    for _, row in valid:
        row["speedup"] = base_row["seconds"] / row["seconds"]
        if row["id"] != baseline:
            points.append({k: row[k] for k in columns})
    artifacts = ("pareto-weights.npz", "ae-tuning-weights.npz", "ae-tuning-selection.json",
                 "ae-tuning-pareto.json", "sod-reference-points.csv", "large-element-weights.npz")
    report = dict(baseline_id=baseline, baseline_seconds=base_row["seconds"], common_cells=n,
                  times=frames, end_time=end, seed=seed, repeats=repeats, numerical_threads=1,
                  platform=platform.platform(), numpy=np.__version__, numba=numba.__version__,
                  python=platform.python_version(),
                  sha256={name: sha256((OUT / name).read_bytes()).hexdigest() for name in artifacts},
                  configurations=[row for _, row in cases])
    (OUT / f"{stem}-campaign.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    write_table(OUT / f"{stem}-points.csv", points)
    render_fronts(*eligible_fronts(points), OUT / f"{stem}-fronts.png", title)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
