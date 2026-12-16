"""Benchmark enlarged local elements and revised Pareto fronts on the same output mesh."""

import json

import numpy as np
from autoencoder import Gate
from continuous_elements import (
    BatchedDG0,
    BatchedLinearDG,
    ContinuousGate,
    ContinuousModalPOD,
    ContinuousPOD,
    MultiMeanGate,
)
from improve_sod import transfer
from pareto_elements import CommonOutput
from pareto_sod import OUT, N, candidates, compare, step_counts
from threadpoolctl import threadpool_limits


def study_cases():
    with (
        np.load(OUT / "pareto-weights.npz") as standard,
        np.load(OUT / "large-element-weights.npz") as wide,
    ):
        w = {**standard, **wide}
    cases = candidates(w)
    for _, row in cases:
        row["variant"] = "previous"

    def add(method, model, steps, variant, **settings):
        solver = CommonOutput(model, N)
        for count in steps:
            cases.append(
                (
                    solver,
                    dict(
                        id=f"{method}-size-{len(cases)}",
                        method=method,
                        steps=count,
                        variant=variant,
                        **settings,
                    ),
                )
            )

    # Give full DG the same compiled Runge–Kutta batching as the revised POD.
    for model, row in list(cases):
        if row["method"] == "DG":
            n = row["native_cells"]
            p = row["degree"]
            contact = row["contact_flux"]
            batched = (
                BatchedLinearDG(n, N, contact) if p else BatchedDG0(n, contact=contact)
            )
            add(
                "DG",
                batched,
                [row["steps"]],
                "batched",
                native_cells=n,
                degree=p,
                contact_flux=contact,
            )

    for size in (4, 8, 16, 32, 64):
        for cells in (1024, 4096):
            blocks = cells // size
            for corpus in ("original16", "targeted64"):
                prefix = f"{corpus}_s{size}"
                common = {
                    "native_cells": cells,
                    "block_size": size,
                    "corpus": corpus,
                    "training_times_per_tube": 17,
                    "contact_flux": True,
                }
                # Identical time counts isolate element-size effects on the fine mesh;
                # the remaining settings test speed and accuracy at different CFLs.
                extra = (
                    (360, 720, 1440) if cells == N and corpus == "targeted64" else ()
                )
                add(
                    "POD",
                    ContinuousPOD(cells, w[prefix + "_mode"]),
                    step_counts(blocks, (0.55, 0.8, 1.0, 1.4, 2.0), extra),
                    "continuous",
                    rank=2,
                    **common,
                )
                for submeans in (1, size // 16) if cells == N and size >= 32 else (1,):
                    label = (
                        prefix
                        + (f"_m{submeans}" if submeans > 1 else "")
                        + "_rational_h4_"
                    )
                    gate = Gate(
                        *(w[label + k] for k in ("hidden", "bias", "output")),
                        float(w[label + "offset"]),
                        "rational",
                    )
                    model = (
                        MultiMeanGate(cells, size, w["scales"], gate, submeans)
                        if submeans > 1
                        else ContinuousGate(cells, size, w["scales"], gate)
                    )
                    counts = step_counts(
                        blocks * submeans, (0.38, 0.5, 0.7, 1.0, 1.4), extra
                    )
                    add(
                        "AE",
                        model,
                        counts,
                        "continuous",
                        submeans=submeans,
                        activation="rational",
                        hidden=4,
                        **common,
                    )
                    if submeans == 1 and corpus == "targeted64" and cells == N:
                        # Preserve contact steepening and the Hancock step but disable the neural blend.
                        control = ContinuousGate(cells, size, w["scales"], gate)
                        control.threshold = np.inf
                        add(
                            "Control", control, counts, "gate_off", submeans=1, **common
                        )
                if size >= 32 and cells == N:
                    rank = 2 * (size // 16)
                    model = ContinuousModalPOD(cells, w[prefix + "_basis"][:, :rank])
                    add(
                        "POD",
                        model,
                        step_counts(blocks, (rank * 0.8, rank * 1.6), extra),
                        "continuous",
                        rank=rank,
                        **common,
                    )
    return cases


def run():
    cases = study_cases()
    report = compare(cases, output_file="element-size-pareto.json")
    # Check each revised method at the strict target on two independent analytic jumps.
    best = {}
    for method in ("POD", "AE"):
        model, row = min(
            (
                (model, r)
                for model, r in cases
                if r["method"] == method
                and r["variant"] == "continuous"
                and "seconds" in r
                and r["error"]["mean"] <= 0.003
            ),
            key=lambda pair: pair[1]["seconds"],
        )
        best[row["id"]] = (model, row["steps"])
    report["transfer"] = transfer(best)
    (OUT / "element-size-pareto.json").write_text(
        json.dumps(report, indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
