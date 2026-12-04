"""Check exported Burgers decoders and nonlinear reduced assembly with tiny artifacts."""

from hashlib import sha256
import pickle

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.special import expit

from ddom_burgers.config import BoundaryConfig
from ddom_burgers.ddfom import BurgersDDFOMModel
from ddom_burgers.ddrom import BurgersDDROMModel
from ddom_burgers.ddrom.artifacts import (
    ARTIFACT_SCHEMA_VERSION,
    SCALAR_ORDERING,
    STATE_ORDERING,
    load_manifold_pair,
    load_nonlinear_decoder_manifold,
)
from ddom_burgers.grid import CellCenteredGrid
from ddom_burgers.indexing import SubdomainLayout


def make_decoder_payload(grid, subdomains, field, activation):
    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "kind": "ae",
        "field": field,
        "input_size": 4,
        "latent_size": 2,
        "grid": grid.to_canonical_dict(),
        "decomposition": subdomains.to_canonical_dict(),
        "local_shape": [2, 2],
        "state_ordering": STATE_ORDERING,
        "scalar_ordering": SCALAR_ORDERING,
        "shared_across_subdomains": True,
        "dataset": {
            "identifier": "synthetic-decoder-test",
            "fingerprint": sha256(b"synthetic decoder").hexdigest(),
            "train_split": [0],
            "validation_split": [1],
            "test_split": [2],
        },
        "en_hidden_sizes": [],
        "activation": activation,
        "encoder_layer_dimensions": [4, 2],
        "decoder_layer_dimensions": [2, 3, 4],
        "normalization": {"mode": "identity", "kind": "identity", "absorbed_into_weights": True},
        "stored_dtype": "float64",
        "runtime_dtype": "float64",
        "en_W1": np.array([[0.8, 0.0, -0.2, 0.4], [0.3, -0.5, 0.0, 0.2]]),
        "en_b1": np.array([0.1, -0.2]),
        "de_W1": np.array([[0.7, -0.4], [-0.3, 0.9], [0.5, 0.2]]),
        "de_b1": np.array([0.25, -0.35, 0.1]),
        "de_W2": sp.csr_matrix([[1.2, 0.0, -0.3], [0.0, -0.7, 0.6],
                                [0.0, 0.0, 0.0], [0.3, -0.2, 0.0]]),
        "de_b2": np.array([0.2, -0.1, 0.45, -0.05]),
    }


@pytest.fixture
def training_layout():
    grid = CellCenteredGrid(0, 1, 0, 1, Nx=4, Ny=2)
    return grid, SubdomainLayout(grid, 2, 1)


def write_artifact(path, payload):
    with path.open("wb") as stream:
        pickle.dump(payload, stream)
    return path


def dense_output(payload, latent):
    hidden = payload["de_W1"] @ latent + payload["de_b1"]
    if payload["activation"] == "tanh":
        activation = np.tanh(hidden)
    elif payload["activation"] == "sigmoid":
        activation = expit(hidden)
    else:
        activation = hidden * expit(hidden)
    return payload["de_W2"].toarray() @ activation + payload["de_b2"]


def difference_jacobian(function, point, step=1e-6):
    return np.column_stack([
        (function(point + delta) - function(point - delta)) / (2 * step)
        for delta in step * np.eye(point.size)
    ])


@pytest.mark.parametrize("activation", ["silu", "sigmoid", "tanh"])
def test_loaded_decoder_values_and_jacobians_match_independent_reference(tmp_path, training_layout, activation):
    grid, subdomains = training_layout
    payload = make_decoder_payload(grid, subdomains, "u", activation)
    path = write_artifact(tmp_path / "decoder.pkl", payload)
    decoder = load_nonlinear_decoder_manifold(path, "u", grid, subdomains)

    field = np.array([0.1, -0.2, 1.1, 0.4])
    np.testing.assert_allclose(decoder.encode(field), payload["en_W1"] @ field + payload["en_b1"])

    # Two active tiles in a workspace sized for three exercise a partial batch.
    coordinates = np.array([[0.4, -0.8, 12.0], [-0.25, 0.7, -7.0]])
    decoded = np.full((2, 4), np.nan)
    jacobians = np.full((2, 4, 2), np.nan)
    decoder.decode_and_jacobian_batch_into(
        coordinates, decoded, jacobians, np.empty((3, 3)), np.empty((3, 3)),
        np.empty(2), np.empty((2, 2)),
    )
    for tile, point in enumerate(coordinates.T[:2]):
        expected = dense_output(payload, point)
        jacobian = difference_jacobian(lambda z: dense_output(payload, z), point)
        scalar_decoded = np.full(4, np.nan)
        scalar_jacobian = np.full((4, 2), np.nan)
        decoder.decode_and_jacobian_into(
            point, scalar_decoded, scalar_jacobian, np.empty(3), np.empty(3),
        )
        np.testing.assert_allclose(decoded[tile], expected, atol=2e-15, rtol=0)
        np.testing.assert_allclose(scalar_decoded, expected, atol=2e-15, rtol=0)
        np.testing.assert_allclose(decoder.decode(point), expected, atol=2e-15, rtol=0)
        np.testing.assert_allclose(jacobians[tile], jacobian, atol=2e-9, rtol=2e-8)
        np.testing.assert_allclose(scalar_jacobian, jacobian, atol=2e-9, rtol=2e-8)


def test_decoder_artifact_rejects_unabsorbed_normalization(tmp_path, training_layout):
    grid, subdomains = training_layout
    payload = make_decoder_payload(grid, subdomains, "u", "silu")
    payload["normalization"]["absorbed_into_weights"] = False
    path = write_artifact(tmp_path / "decoder.pkl", payload)

    with pytest.raises(ValueError, match="absorbed_into_weights"):
        load_nonlinear_decoder_manifold(path, "u", grid, subdomains)


@pytest.mark.regression
def test_shared_nonlinear_rom_assembles_gradient_and_normal_matrix_on_larger_grid(tmp_path, training_layout):
    training_grid, training_subdomains = training_layout
    paths = {
        field: write_artifact(tmp_path / f"{field}.pkl", make_decoder_payload(
            training_grid, training_subdomains, field, activation,
        ))
        for field, activation in (("u", "silu"), ("v", "tanh"))
    }
    grid = CellCenteredGrid(0, 1.5, 0, 2, Nx=6, Ny=4)
    subdomains = SubdomainLayout(grid, 3, 2)
    u, v, provenance = load_manifold_pair(
        {"kind": "ae", "u_artifact": paths["u"], "v_artifact": paths["v"]}, grid, subdomains,
    )
    for field in paths:
        assert provenance[field]["sha256"] == sha256(paths[field].read_bytes()).hexdigest()

    full_model = BurgersDDFOMModel(grid, subdomains, BoundaryConfig("periodic"), nu=0.04)
    rom = BurgersDDROMModel(full_model, u, v)
    coordinates = np.linspace(-0.3, 0.4, rom.reduced_layout.size)
    previous = rom.decode_global(coordinates[::-1].copy())
    step = {"t_new": 0.025, "dt": 0.025}

    def physical_residual(point):
        evaluation, _ = full_model.assemble_residual_phase(rom.decode_global(point), previous, **step)
        return evaluation.residual.copy()

    residual = physical_residual(coordinates)
    jacobian = difference_jacobian(physical_residual, coordinates)
    stage, cache = rom.assemble_residual_gradient_phase(coordinates, previous, **step)
    normal = rom.assemble_normal_matrix_phase(cache, matrix_format="csr").normal_matrix
    np.testing.assert_allclose(stage.residual, residual, atol=1e-12, rtol=0)
    np.testing.assert_allclose(stage.gradient, jacobian.T @ residual, atol=1e-6, rtol=2e-8)
    np.testing.assert_allclose(normal.toarray(), jacobian.T @ jacobian, atol=2e-6, rtol=2e-8)
