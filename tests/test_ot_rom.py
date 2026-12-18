"""Shared OT POD, projected equations and end-to-end reduced solves."""
import csv

import numpy as np
import pytest

from athena_ot import BUILD
from ddom_burgers.api import ReducedDiscreteModel
from ddom_burgers.ddrom import GaussNewtonConfig
from ddom_ot import OTDDFOMModel
from ot_pod import SharedPOD, fit_shared_pod
from ot_rom import OTDDROMModel
from run_rom import full_trajectory, run
from verify_ot import native_run

native = pytest.mark.skipif(
    not (BUILD / "libot.so").exists(), reason="Run python ddrom-mhd/orszag-tang/build.py for Athena++ tests"
)


@pytest.fixture
def samples():
    model = OTDDFOMModel(8, 8, 2, 2, lx=1.25, ly=0.8, gamma=1.4)
    rng = np.random.default_rng(243)
    q = rng.uniform(-0.2, 0.2, model.shape)
    q[:, 0] += 1.1
    q[:, 3] += 1.7
    q[:, 4:] = 0.1
    snapshots = [q]
    for _ in range(4):
        delta = rng.normal(scale=0.04, size=(6, model.ny, model.nx))
        a = rng.normal(scale=0.002, size=delta.shape[1:])
        delta[4] = (np.roll(a, -1, axis=0) - a) * model.ny / model.ly
        delta[5] = (a - np.roll(a, -1, axis=1)) * model.nx / model.lx
        snapshots.append(q + model.from_fom_state(delta))
    return model, np.stack(snapshots)


@pytest.mark.parametrize("representation", ["state", "curl"])
def test_training_span_transfer_and_save(samples, representation, tmp_path):
    m, data = samples
    pod = fit_shared_pod(m, data, rank=16, representation=representation)
    pod.save(tmp_path / "basis.npz")
    recovered = SharedPOD.load(tmp_path / "basis.npz")
    np.testing.assert_array_equal(recovered.basis, pod.basis)
    np.testing.assert_array_equal(recovered.singular_values, pod.singular_values)
    rom = OTDDROMModel(m, data[0], recovered)
    assert isinstance(rom, ReducedDiscreteModel)
    for x in data:
        np.testing.assert_allclose(rom.decode_global(rom.encode_global(x)), x.ravel(), atol=1e-11)
    other = OTDDFOMModel(16, 8, 4, 2, lx=2*m.lx, ly=m.ly)
    base = np.tile(data[0], (2, 1, 1, 1))
    transferred = OTDDROMModel(other, base, recovered.truncate(6))
    z = np.random.default_rng(67).normal(size=transferred.reduced_layout.size)
    x = transferred.decode_global(z).reshape(other.shape)
    np.testing.assert_allclose(transferred.encode_global(x), z, atol=1e-10)
    if representation == "curl":
        np.testing.assert_allclose(other.div_b(x), other.div_b(base), atol=1e-12)
        np.testing.assert_allclose((x-base)[:, 4:].sum(axis=(0, 2, 3)), 0, atol=1e-12)


def test_reject_incompatible_training_or_target(samples):
    m, data = samples
    pod = fit_shared_pod(m, data, 4)
    with pytest.raises(ValueError, match="training rank"):
        fit_shared_pod(m, data, 17)
    with pytest.raises(ValueError, match="spacing"):
        pod.decoder(OTDDFOMModel(8, 8, 2, 2))
    with pytest.raises(ValueError, match="rank"):
        pod.truncate(0)
    data[-1, 0, 4, 1, 0] += 1.0
    with pytest.raises(ValueError, match="div B"):
        fit_shared_pod(m, data, 4)


@native
@pytest.mark.parametrize("representation", ["state", "curl"])
def test_reduced_gradient_and_normal_matrix_vs_fd(samples, representation):
    m, data = samples
    rom = OTDDROMModel(m, data[0], fit_shared_pod(m, data, 4, representation=representation))
    z = np.random.default_rng(92).normal(scale=0.04, size=rom.reduced_layout.size)
    dt = 0.001
    evaluation, cache = rom.assemble_residual_gradient_phase(z, data[0].ravel(), t_new=dt, dt=dt)
    H = rom.assemble_normal_matrix_phase(cache, matrix_format="dense").normal_matrix

    def residual(coords):
        x = rom.decode_global(coords).reshape(m.shape)
        return m.backward_euler_residual(x, data[0], dt).ravel()

    h = 1e-6
    fd = np.column_stack([(residual(z+h*d) - residual(z-h*d))/(2*h) for d in np.eye(z.size)])
    np.testing.assert_allclose(evaluation.residual, residual(z), atol=1e-14)
    np.testing.assert_allclose(evaluation.gradient, fd.T @ residual(z), rtol=2e-7, atol=1e-9)
    np.testing.assert_allclose(H, fd.T @ fd, rtol=2e-7, atol=2e-9)
    assert np.linalg.norm(H[:4, 4:]) > 1e-6
    np.testing.assert_allclose(H, H.T, atol=1e-14)
    assert np.linalg.eigvalsh(H).min() > 0


@native
def test_cache_and_sparse_normal_matrix(samples):
    m, data = samples
    rom = OTDDROMModel(m, data[0], fit_shared_pod(m, data, 4))
    z = np.zeros(rom.reduced_layout.size)

    def phase():
        return rom.assemble_residual_gradient_phase(z, data[0].ravel(), t_new=0.001, dt=0.001)[1]

    stale, current = phase(), phase()
    with pytest.raises(RuntimeError, match="stale"):
        rom.assemble_normal_matrix_phase(stale, matrix_format="dense")
    dense = rom.assemble_normal_matrix_phase(current, matrix_format="dense").normal_matrix
    with pytest.raises(RuntimeError, match="consumed"):
        rom.assemble_normal_matrix_phase(current, matrix_format="dense")
    csc = rom.assemble_normal_matrix_phase(phase(), matrix_format="csc").normal_matrix
    np.testing.assert_allclose(csc.toarray(), dense, atol=1e-14)
    a, _ = rom.step(z, 0.001, t_new=0.001)
    b, _ = rom.step(z, 0.001, t_new=0.001, solver="sparse_direct")
    np.testing.assert_allclose(a.state, b.state, atol=1e-12)


@native
@pytest.mark.regression
def test_full_basis_recovers_full_order_newton():
    m = OTDDFOMModel(8, 8, 2, 2)
    dt = 0.002
    initial = m.from_fom_state(native_run(m, dt)[0])
    reference = full_trajectory(m, initial, dt, 3)
    # A rotated orthogonal basis tests all local coordinate mappings.
    basis, _ = np.linalg.qr(np.random.default_rng(4).normal(size=(96, 96)))
    rom = OTDDROMModel(m, initial, SharedPOD((4, 4), (1/8, 1/8), "state", basis, np.ones(96)))
    config = GaussNewtonConfig(1e-12, 1e-12, 0.0, 1e-12, 10)
    z = rom.encode_global(initial)
    for step in range(1, 4):
        result, x = rom.step(z, dt, t_new=step*dt, config=config)
        np.testing.assert_allclose(x, reference[step], rtol=0, atol=2e-11)
        z = result.state


@native
@pytest.mark.regression
def test_held_out_rollout_and_saved_coordinates(tmp_path):
    run((6, 12), steps=3, output=tmp_path)
    with (tmp_path / "diagnostics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6
    assert float(rows[-1]["relative_error"]) < float(rows[2]["relative_error"]) < 0.02
    assert max(float(row["max_div_b"]) for row in rows) < 1e-12
    pod = SharedPOD.load(tmp_path / "pod.npz")
    m = OTDDFOMModel(24, 12, 6, 3, lx=2)
    with np.load(tmp_path / "reference.npz") as f:
        initial = f["reference"][0]
    rom = OTDDROMModel(m, initial, pod)
    with np.load(tmp_path / "rank_12.npz") as f:
        for z, x in zip(f["z"], f["states"]):
            np.testing.assert_allclose(rom.decode_global(z), x.ravel(), atol=1e-14)
