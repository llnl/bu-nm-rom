"""Evaluate new layouts without fitting modes or choosing a new rank."""

import hashlib
import json
import numpy as np

from demo import ROOT, STEPS, TracerROM, initial, integrate, transport, wide_modes
from scaleup import N, PLUMES, RANK
from long_run import CHUNKS


def layouts():
    # Keep amplitudes and radii fixed. Reflect both axes, then separately
    # arrange two columns of four plumes with overlapping vertical supports.
    yield "reflected", [(32 - x, 32 - z, r, a) for x, z, r, a in PLUMES]
    yield "paired", [
        (7 + 16 * (i % 2), 4 + 8 * (i // 2), r, a)
        for i, (_, _, r, a) in enumerate(PLUMES)
    ]


def evaluate(plumes, model, operator):
    field = sum(a * initial(N, r, x, z) for x, z, r, a in plumes)
    mass = field.sum()
    state = model.project(field)
    errors = []
    drift = 0.0
    for chunk in range(CHUNKS):
        full = integrate(operator, field.ravel()).reshape(-1, N, N)
        field = full[-1].copy()
        history = model.advance(state)
        state = history[:, -1].copy()
        rom = model.reconstruct(history)
        start = int(chunk > 0)
        for x, y in zip(full[start:], rom[start:]):
            errors.append(float(np.sqrt(np.sum((x - y) ** 2) / np.sum(x**2))))
        drift = max(drift, float(np.max(abs(rom.sum((1, 2)) / mass - 1))))
    assert len(errors) == STEPS * CHUNKS + 1 and np.isfinite(errors).all()
    assert drift < 1e-12
    return dict(
        plumes=plumes,
        error_80=errors[STEPS],
        error_800=errors[-1],
        peak_error=max(errors),
        max_mass_drift=drift,
    )


if __name__ == "__main__":
    model = TracerROM(wide_modes(), RANK, N)
    operator = transport(N, 8)
    results = dict(
        grid=N,
        rank=RANK,
        basis_sha256=hashlib.sha256(
            (ROOT / "wide_pod_12.npy").read_bytes()
        ).hexdigest(),
        cases={name: evaluate(plumes, model, operator) for name, plumes in layouts()},
    )
    (ROOT / "layouts.json").write_text(json.dumps(results, indent=2) + "\n")
    for name, result in results["cases"].items():
        print(
            name,
            result["error_80"],
            result["error_800"],
            result["peak_error"],
            result["max_mass_drift"],
        )
