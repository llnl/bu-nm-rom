"""Compare coarse DG(0) and the selected DD-FEMs at equal state size and time step."""

import json
import platform
from time import perf_counter

import numpy as np
from benchmark import END, FRAMES, STEPS, relative_l1
from compare_manifolds import front_metrics
from improve_sod import REDUCED_STEPS, ROOT, N, load_selected_models
from shock_tube import conserved, exact, primitive
from sod_elements import CompiledDG, rollout
from threadpoolctl import threadpool_limits


def centers(cells):
    return (np.arange(cells) + 0.5) / cells


def compare():
    selected = load_selected_models(N)
    fine_initial = conserved(exact(centers(N), 0.0))
    sizes = {model.encode(fine_initial).size for model in selected.values()}
    if len(sizes) != 1:
        raise ValueError("The selected DD-FEM state sizes differ")
    unknowns = sizes.pop()
    coarse_cells, remainder = divmod(unknowns, 3)
    if remainder or N % coarse_cells:
        raise ValueError("An exactly matched nested DG mesh is required")

    plans = {
        "fine_dg": (CompiledDG(N, contact=True), STEPS),
        "coarse_dg": (CompiledDG(coarse_cells, contact=True), REDUCED_STEPS),
        "pod": (selected["pod"], REDUCED_STEPS),
        "ae": (selected["ae"], REDUCED_STEPS),
        "fine_rusanov": (CompiledDG(N), STEPS),
        "coarse_rusanov": (CompiledDG(coarse_cells), REDUCED_STEPS),
    }
    initials = {n: conserved(exact(centers(n), 0.0)) for n in (N, coarse_cells)}
    for model, steps in plans.values():
        rollout(model, initials[model.cells], 4, 2, 4 * END / steps)

    repeats = 9
    timings = {key: [] for key in plans}
    native_timings = {key: [] for key in plans}
    final, native_width, budgets = {}, {}, {}
    rng = np.random.default_rng(417)
    for rep in range(repeats):
        for key in rng.permutation(list(plans)):
            model, steps = plans[key]
            initial = initials[model.cells]
            start = perf_counter()
            _, fields, balance = rollout(model, initial, steps, FRAMES, END)
            native_end = perf_counter()
            # DG(0) is piecewise constant. This evaluates the actual coarse solution
            # at the same 4,096 locations returned by the fine and reduced solves.
            native_final = fields[-1]
            if model.cells != N:
                fields = np.repeat(fields, N // model.cells, axis=1)
                output_end = perf_counter()
            else:
                output_end = native_end
            timings[key].append(output_end - start)
            native_timings[key].append(native_end - start)
            if rep == 0:
                final[key] = primitive(fields[-1])
                _, width = front_metrics(
                    centers(model.cells), primitive(native_final), END
                )
                native_width[key] = width * N / model.cells
                budgets[key] = np.abs(balance).max(axis=0).tolist()
            del fields, native_final

    truth = exact(centers(N), END)
    seconds = {key: float(np.median(values)) for key, values in timings.items()}
    methods = {}
    for key, (model, steps) in plans.items():
        fine = "fine_dg" if model.contact else "fine_rusanov"
        methods[key] = {
            "native_output_cells": model.cells,
            "unknowns": model.encode(initials[model.cells]).size,
            "steps": steps,
            "dt": END / steps,
            "contact_corrected_flux": model.contact,
            "median_seconds": seconds[key],
            "median_native_output_seconds": float(np.median(native_timings[key])),
            "timing_samples_seconds": timings[key],
            "speedup_vs_same_flux_fine_DG": seconds[fine] / seconds[key],
            "final_relative_L1_exact": relative_l1(final[key], truth).tolist(),
            "final_relative_L1_same_flux_fine_DG": relative_l1(
                final[key], final[fine]
            ).tolist(),
            "shock_width_in_fine_cells": native_width[key],
            "peak_abs_conservation_residual": budgets[key],
        }
    report = {
        "end_time": END,
        "common_output_cells": N,
        "saved_outputs": FRAMES,
        "timing_repeats": repeats,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "field_order": ["density", "velocity", "pressure"],
        "methods": methods,
    }
    path = ROOT / "results/coarse-dg-comparison.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        print(json.dumps(compare(), indent=2))
