"""Load and validate frozen POD bases and shallow residual decoders."""

import json

import numpy as np
from scipy.special import expit

from native import sha256


TILE_GEOMETRY = "p2-p1-zero-trace-v1"
HISTORICAL_TILE_SHA256 = "4d66f486c9cf77f5e706f2ff2992ca745ccb91933294e3c54bdfba0ebbd9de95"


ACTIVATIONS = {
    "tanh": np.tanh,
    "softsign": lambda x: x / (1. + np.abs(x)),
    "sine": np.sin,
    "silu": lambda x: x * expit(x),
}


class ResidualDecoder:
    """A sparse shallow network predicting zero-trace correction coefficients."""

    def __init__(self, activation, modes, correction_modes, input_weight, bias, output_weight):
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unsupported decoder activation: {activation!r}")
        self.activation = ACTIVATIONS[activation]
        self.modes, self.correction_modes, self.input_weight, self.bias, self.output_weight = [
            np.asarray(a, dtype=float, order="C")
            for a in (modes, correction_modes, input_weight, bias, output_weight)
        ]
        if self.input_weight.ndim != 2 or self.output_weight.ndim != 2 or self.modes.ndim != 2:
            raise ValueError("Expected matrices for the local modes and decoder weights")
        self.rank, self.width = self.input_weight.shape
        interior = self.modes.shape[0]
        self.correction_rank = self.output_weight.shape[1]
        if (min(interior, self.rank, self.width, self.correction_rank) < 1 or
                self.modes.shape != (interior, self.rank + 3) or
                self.correction_modes.shape != (interior, self.correction_rank) or
                self.bias.shape != (self.width,) or
                self.output_weight.shape != (self.width, self.correction_rank)):
            raise ValueError("Inconsistent decoder dimensions or missing three analytic test coordinates")
        if not all(np.isfinite(a).all() for a in (self.modes, self.correction_modes, self.input_weight,
                                                  self.bias, self.output_weight)):
            raise ValueError("The saved model has nonfinite parameters")
        self.zero_activation = self.activation(self.bias)

    def coefficients(self, state):
        preactivation = state[..., :self.rank] @ self.input_weight + self.bias
        return (self.activation(preactivation) - self.zero_activation) @ self.output_weight

    def correction(self, state):
        return self.coefficients(state) @ self.correction_modes.T

    def decode(self, model, state):
        velocity = model.decode(state)
        # The local interior indices are disjoint across tiles and exclude every shared trace.
        velocity.ravel()[model._ii] += self.correction(state).reshape(model._ii.shape)
        return velocity


def read_decoder(path):
    metadata_path = path.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("converged") is not True:
        raise ValueError(f"The donor training convergence gate did not pass: {metadata_path}")
    if sha256(path) != metadata["model_sha256"]:
        raise ValueError(f"Frozen autoencoder model checksum differs from {metadata_path}")
    with np.load(path, allow_pickle=False) as weights:
        decoder = ResidualDecoder(metadata["activation"], weights["modes"], weights["correction_modes"],
                                  weights["input_weight"], weights["bias"], weights["output_weight"])
    if (decoder.rank, decoder.width, decoder.correction_rank) != (
            metadata["latent_rank"], metadata["width"], metadata["correction_rank"]):
        raise ValueError("Frozen autoencoder dimensions differ from the training manifest")
    if not np.isfinite(metadata["density"]) or not 0. < metadata["density"] <= 1.:
        raise ValueError("The training manifest specifies an invalid mask density")
    return decoder, metadata, metadata_path


def local_test_function_matrix(tile, modes):
    test = np.zeros((tile.M.shape[0], modes.shape[1] + len(tile.boundary)))
    test[tile.interior] = np.column_stack([modes, tile.lift])
    test[tile.boundary, modes.shape[1]:] = np.eye(len(tile.boundary))
    return test


def constraint_metrics(tile, model, decoder):
    """Bound the couplings that must vanish for the fixed-test time step."""
    test = local_test_function_matrix(tile, model._T[:, :model.r])
    correction = decoder.correction_modes
    divergence = float(np.max(np.abs(tile.B[:, tile.interior] @ correction)))
    metrics = {"max_abs_local_weak_divergence": divergence}
    for name, matrix in [("mass", tile.M), ("stiffness", tile.K)]:
        load = matrix[:, tile.interior] @ correction
        coupling = test.T @ load
        test_scale = np.sqrt(np.sum(test * (matrix @ test), axis=0))
        correction_scale = np.sqrt(np.sum(correction * load[tile.interior], axis=0))
        if (not (np.isfinite(test_scale).all() and np.isfinite(correction_scale).all()) or
                np.any(test_scale <= 0.) or np.any(correction_scale <= 0.)):
            raise ValueError(f"Degenerate {name} norm in the local test or correction space")
        relative = coupling / (test_scale[:, None] * correction_scale)
        metrics[f"max_abs_test_{name}_coupling"] = float(np.max(np.abs(coupling)))
        metrics[f"max_scaled_test_{name}_coupling"] = float(np.max(np.abs(relative)))
    if (not all(np.isfinite(value) for value in metrics.values()) or divergence > 2e-10 or
            max(metrics[f"max_scaled_test_{name}_coupling"] for name in ("mass", "stiffness")) > 1e-9):
        raise ValueError(f"Autoencoder correction changes the fixed-test saddle equations: {metrics}")
    return metrics


def read_modes(path, settings, rank):
    learned, analytic = settings["learned_coordinates"], settings["analytic_coordinates"]
    if analytic != 3 or not 1 <= rank <= learned:
        raise ValueError(f"Choose rank in [1, {learned}] with three kept analytic coordinates")
    with np.load(path, allow_pickle=False) as archive:
        modes, eigenvalues = archive["modes"], archive["eigenvalues"]
    if modes.ndim != 2 or modes.shape[1] != learned + analytic or eigenvalues.shape != (learned,):
        raise ValueError("The basis archive has an invalid learned or analytic rank")
    if not np.isfinite(modes).all() or not np.isfinite(eigenvalues).all() or np.any(eigenvalues <= 0.):
        raise ValueError("The basis archive has invalid mode or eigenvalue data")
    selected = np.column_stack((modes[:, :rank], modes[:, learned:]))
    total = settings.get("total_snapshot_energy_excluding_analytic")
    if total is None:
        total = float(eigenvalues.sum()) / settings["retained_fraction_excluding_analytic"]
    return selected, float(eigenvalues[:rank].sum() / total)


def load_artifact(args):
    if args.model is not None:
        if args.rank is not None:
            raise ValueError("The autoencoder manifest fixes its learned rank")
        decoder, info, path = read_decoder(args.model)
        manifest = {"model": str(args.model.resolve()), "basis_variant": info.get("basis_variant", "mass"),
                    "decoder_objective": info.get("decoder_objective", info.get("training_metric", "mass"))}
        manifest.update({name: info[name] for name in ("latent_rank", "activation", "width", "density", "seed",
                                                       "correction_rank")})
        return decoder.modes, decoder, info, path, manifest, sha256(args.model)

    if args.rank is None:
        raise ValueError("A POD basis requires a learned rank")
    path = args.basis.with_suffix(".json")
    if not path.is_file():
        path = args.basis.with_name("summary.json")
    info = json.loads(path.read_text())
    basis_hash = sha256(args.basis)
    geometry = info.get("tile_geometry")
    legacy_geometry = info.get("source_sha256", {}).get("dd_core.py") == HISTORICAL_TILE_SHA256
    if basis_hash != info["basis_sha256"]:
        raise ValueError(f"Frozen POD basis checksum differs from {path}")
    if geometry != TILE_GEOMETRY and (geometry is not None or not legacy_geometry):
        raise ValueError(f"Unsupported POD finite-element tile geometry in {path}")
    modes, retained = read_modes(args.basis, info, args.rank)
    settings = {"basis": str(args.basis.resolve()), "basis_variant": info.get("basis_variant", "mass"),
                "retained_weighted_snapshot_energy": retained}
    return modes, None, info, path, settings, basis_hash
