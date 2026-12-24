"""Check representation, flux assembly, SSP-RK2 stages and independent evolution."""

import json
from types import SimpleNamespace

import numpy as np

from autoencoder import Gate
from continuous_elements import CellAverageGate, MultiMeanGate
from pareto_elements import ModalPOD, limit_pod
from pareto_sod import OUT
from shock_tube import conserved, exact
from sod_elements import CompiledDG, rollout


def check_recovery():
    cells, width = 64, 4
    x = (np.arange(cells) + 0.5) / cells
    smooth = conserved(np.column_stack((
        1 + 0.1 * np.sin(12 * x),
        0.1 + 0.22 * np.cos(9 * x),
        0.8 + 0.04 * np.sin(7 * x),
    )))
    # Complete a donor-fitted basis with directions outside its retained space.
    with np.load(OUT / "pareto-weights.npz") as w:
        basis, _ = np.linalg.qr(w["targeted64_s4_basis"][:, :2], mode="complete")
        basis[:, 0] *= np.sign(basis[0, 0])
        key = "targeted64_s4_rational_h4_"
        gate = Gate(*(w[key + k] for k in ("hidden", "bias", "output")),
                    float(w[key + "offset"]), "rational")
        ae = CellAverageGate(cells, width, w["scales"], gate, width)
        face_ae = MultiMeanGate(cells, width, w["scales"], gate, width)
    pod = ModalPOD(cells, basis)
    # Controlled replays of the earlier spatial and time-update policies.
    # Omitting advance selects rollout's standard SSP-RK2 loop.
    face_rk2 = SimpleNamespace(cells=cells, encode=face_ae.encode,
                               decode=face_ae.decode, rhs=face_ae.rhs)

    def previous_limiter(z):
        return limit_pod(z, basis[:, 1:] @ z[:, 1:], width)

    limited_pod = SimpleNamespace(cells=cells, encode=pod.encode, decode=pod.decode,
                                  rhs=pod.rhs, limit=previous_limiter)
    dg = CompiledDG(cells, contact=True)
    report = {}
    for name, q in (("smooth", smooth), ("Sod", conserved(exact(x, 0)))):
        dt = 0.12 / 96
        r0, b0 = dg.rhs(q)
        stage = q + dt * r0
        r1, b1 = dg.rhs(stage)
        updated = 0.5 * (q + stage + dt * r1)
        times, trajectory, balance = rollout(dg, q, 96, 9, 0.12)
        for method, m in (("POD", pod), ("AE", ae)):
            z = m.encode(q)
            rhs, b = m.rhs(z)
            stage_z = z + dt * rhs
            if hasattr(m, "limit"):
                stage_z = m.limit(stage_z)
            second, bs = m.rhs(stage_z)
            updated_z = 0.5 * (z + stage_z + dt * second)
            if hasattr(m, "limit"):
                updated_z = m.limit(updated_z)
            t, saved, budget = rollout(m, q, 96, 9, 0.12)
            errors = {}

            def compare(label, actual, expected, tolerance):
                errors[label] = float(np.max(np.abs(actual - expected)))
                np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance,
                                           err_msg=f"{method}/{name}/{label}")

            compare("roundtrip", m.decode(z), q, 3e-14)
            compare("residual", rhs, m.encode(r0), 2e-12)
            compare("predictor", m.decode(stage_z), stage, 3e-14)
            compare("second_residual", second, m.encode(r1), 2e-12)
            compare("corrector", m.decode(updated_z), updated, 3e-14)
            compare("boundary_flux", np.stack((b, bs)), np.stack((b0, b1)), 3e-14)
            compare("times", t, times, 0)
            compare("rollout", saved, trajectory, 2e-12)
            compare("balance", budget, balance, 3e-14)
            report[f"{method}/{name}"] = errors

        _, limited, _ = rollout(limited_pod, q, 96, 9, 0.12)
        _, faces_rk, _ = rollout(face_rk2, q, 96, 9, 0.12)
        _, faces_hancock, _ = rollout(face_ae, q, 96, 9, 0.12)
        report[f"policy_comparison/{name}"] = {
            "pod_previous_limiter_vs_native": float(np.max(np.abs(limited - trajectory))),
            "ae_face_rk2_vs_native": float(np.max(np.abs(faces_rk - trajectory))),
            "ae_face_hancock_vs_face_rk2": float(np.max(np.abs(faces_hancock - faces_rk))),
            "ae_face_hancock_vs_native": float(np.max(np.abs(faces_hancock - trajectory))),
        }
    return report


if __name__ == "__main__":
    print(json.dumps(check_recovery(), indent=2))
