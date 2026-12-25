"""Time the locally selected decoders and matched controls on the global Sod tube."""

import json

import numpy as np
from threadpoolctl import threadpool_limits

from compare_element_sizes import study_cases
from improve_sod import transfer
from pareto_elements import CommonOutput
from pareto_sod import METRICS, OUT, N, compare, frontier, step_counts
from tune_autoencoder import gate_from, model_for


def build_cases(selection, weights):
    previous = json.loads((OUT / "element-size-pareto.json").read_text())
    old_front = {
        key for method in ("POD", "AE") for key in previous["fronts"]["mean"][method]
    }
    cases = []
    for model, row in study_cases():
        if row["method"] == "DG":
            group = "full_dg"
        elif row["method"] == "AE" and (
            row["variant"] == "continuous" or row["id"] in old_front
        ):
            group = "previous_ae"
        elif row["method"] == "POD" and row["id"] in old_front:
            group = "previous_pod"
        else:
            continue
        cases.append((model, dict(row, study=group)))

    for geometry in selection["geometries"]:
        size, latent = geometry["size"], geometry["latent_per_field"]
        for cells in (1024, 2048, N) if latent == 1 else (N,):
            groups = cells * latent // size
            extra = (
                (1440,) if cells == N and (size in (16, 32) or groups == 1024) else ()
            )
            if cells == N and size == 8 and latent == 1:
                extra += (520, 720)
            factors = (
                (0.38, 0.45, 0.53, 0.62, 0.72, 0.85, 1.0, 1.3, 1.6)
                if latent == 1
                else (0.45, 0.7, 1.0, 1.3)
            )
            for label in ("selected", "anchor", "gate_off"):
                data = geometry["models"]["selected" if label == "gate_off" else label]
                spec = data["spec"]
                gate = gate_from(weights, data["key"], spec["activation"])
                solver = CommonOutput(
                    model_for(
                        size,
                        latent,
                        spec,
                        gate,
                        cells,
                        np.inf if label == "gate_off" else data["threshold"],
                        data["logit_bias"],
                    ),
                    N,
                )
                for steps in step_counts(groups, factors, extra):
                    key = f"{label}-n{cells}-s{size}-k{latent}-t{steps}"
                    cases.append(
                        (
                            solver,
                            {
                                "id": key,
                                "method": "Control" if label == "gate_off" else "AE",
                                "study": label,
                                "native_cells": cells,
                                "block_size": size,
                                "submeans": latent,
                                "steps": steps,
                                "model_key": data["key"],
                                "contact_flux": True,
                            },
                        )
                    )
    return cases


def paired_holdout(selected, anchor, seed=4309):
    """Resample independent tubes, keeping the two time-step settings paired."""
    if selected is None or anchor is None:
        return None
    a, b = (np.asarray(v).reshape(-1, 2).mean(axis=1) for v in (selected, anchor))
    idx = np.random.default_rng(seed).integers(0, len(a), (5000, len(a)))
    differences = a - b
    return {
        "selected_mean": float(a.mean()),
        "anchor_mean": float(b.mean()),
        "mean_difference": float(differences.mean()),
        "improved_tubes": int((a < b).sum()),
        "tubes": len(a),
        "difference_ci95": np.percentile(
            differences[idx].mean(axis=1), [2.5, 97.5]
        ).tolist(),
    }


def run():
    selection = json.loads((OUT / "ae-tuning-selection.json").read_text())
    with np.load(OUT / "ae-tuning-weights.npz") as weights:
        cases = build_cases(selection, weights)
    filename = "ae-tuning-pareto.json"
    report = compare(cases, output_file=filename)
    valid = [r for _, r in cases if "seconds" in r]
    studies = sorted({r["study"] for r in valid})
    report["study_fronts"] = {
        metric: {
            study: [
                r["id"]
                for r in frontier([r for r in valid if r["study"] == study], metric)
            ]
            for study in studies
        }
        for metric in METRICS
    }
    report["holdout"] = {
        geom["models"]["selected"]["key"]: paired_holdout(
            geom["models"]["selected"]["untouched_scores"],
            geom["models"]["anchor"]["untouched_scores"],
        )
        for geom in selection["geometries"]
    }
    report["at_target"] = {
        str(percent): {
            study: min(
                (
                    r
                    for r in valid
                    if r["study"] == study and 100 * r["error"]["mean"] <= percent
                ),
                key=lambda r: r["seconds"],
                default={},
            ).get("id")
            for study in studies
        }
        for percent in (0.15, 0.2, 0.25, 0.3, 0.5, 1.0)
    }
    target_ids = report["at_target"]["0.3"]
    transfer_ids = [target_ids[g] for g in ("selected", "previous_ae", "anchor")]
    if target_ids["selected"]:
        transfer_ids += [
            target_ids["selected"].replace("selected-", p, 1)
            for p in ("anchor-", "gate_off-")
        ]
    report["transfer"] = {}
    for model, row in cases:
        if row["id"] in transfer_ids:
            try:
                result = transfer({row["id"]: (model, row["steps"])})
                report["transfer"][row["id"]] = {
                    name: case["models"][row["id"]] for name, case in result.items()
                }
            except (
                ValueError,
                FloatingPointError,
                ZeroDivisionError,
                OverflowError,
            ) as exc:
                report["transfer"][row["id"]] = {"rejected": str(exc)}
    (OUT / filename).write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
