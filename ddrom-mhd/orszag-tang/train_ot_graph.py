"""Fit Youngkyu's fixed-POD graph autoencoder on staggered OT changes.

The private ideal-ot-ae package is a training-only dependency. Checkpoints
hold arrays for a NumPy online solver, with no pickle or private source.
"""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
import zipfile

import numpy as np
import torch

from vortex_native import NativeCase
from ot_patches import fit_patch_pod
from ot_pod import _curl_features

REVISION = "87c30c7c36f2690e90b6f90588ee676eac24e907"


def load_architecture(archive):
    with zipfile.ZipFile(archive) as z:
        if z.comment.decode() != REVISION:
            raise ValueError(f"Expected ideal-ot-ae archive at {REVISION}")
        member, = [s for s in z.namelist() if s.endswith("/ot_mhd_ae/model.py")]
    prefix = str(archive.resolve()) + "/" + member.split("/")[0]
    sys.path.insert(0, prefix)
    from ot_mhd_ae import model
    if not model.__file__.startswith(prefix + "/"):
        raise ImportError("A different ot_mhd_ae is already loaded")
    return model.PODGraphAutoencoder


def feature_batch(model, delta):
    # The six-slot network interface uses four conserved changes, the
    # scaled corner potential and one unused zero slot. No primitive floors.
    x = _curl_features(model, delta)
    return torch.from_numpy(np.concatenate((x, np.zeros_like(x[:, :1])), axis=1))


def prepare(architecture, basis, cases, rank, hidden, stride, seed):
    p, _ = basis.tile_shape
    k = basis.rank - rank
    ae = architecture(input_shape=(6, p, p), latent_dimension=rank, correction_dimension=k,
                      hidden_width=hidden, seed=seed, basis_mode="fixed_pod", conserve=False).double()
    modes = torch.from_numpy(basis.basis.T.copy())
    with torch.no_grad():
        for module in (ae.encoder, ae.decoder):
            module.pod_basis.zero_()
            module.pod_basis[:, :5*p*p].copy_(modes[:rank])
            module.fitted.fill_(True)
        ae.decoder.correction_basis.zero_()
        ae.decoder.correction_basis[:, :5*p*p].copy_(modes[rank:])
        ae.pod_singular_values.copy_(torch.from_numpy(basis.singular_values[:basis.rank].copy()))
        codes, coeffs = [], []
        for case in cases:
            initial = case.frame(0)
            for j in range(stride, case.frames, stride):
                features = feature_batch(case.model, case.frame(j)-initial)
                codes.append(ae.encoder(features))
                coeffs.append(features.flatten(1) @ ae.decoder.correction_basis.T)
        z = torch.cat(codes)
        y = torch.cat(coeffs)
        ae.decoder.latent_scale.copy_(z.square().mean(0).sqrt())
    return ae, z, y


def train(architecture, root, out, indices, patch, rank, correction, hidden, steps, stride, seed,
          *, cases=None, provenance=None):
    if min(rank, correction, hidden, steps, stride) < 1:
        raise ValueError("Training dimensions, steps and stride must be positive")
    if not indices or len(indices) != len(set(indices)):
        raise ValueError("Expected distinct training trajectories")
    started = perf_counter()
    torch.manual_seed(seed)
    if cases is None:
        cases = [NativeCase(root, 1, i, 512, patch, 101) for i in indices]
    if [c.index for c in cases] != list(indices):
        raise ValueError("Mismatched training IDs")
    for case in cases:
        case.check_initial()
    basis = fit_patch_pod(cases, rank+correction, stride)
    ae, z, y = prepare(architecture, basis, cases, rank, hidden, stride, seed)
    net = ae.decoder.mlp
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    x = z / ae.decoder.latent_scale
    scale = y.square().mean()
    zero = x[:1]*0

    def loss(batch):
        # For orthonormal correction rows, this has the same gradient as
        # raw field MSE up to a constant multiplier. Pin the IC exactly.
        return (net(x[batch])-net(zero)-y[batch]).square().mean()/scale

    for _ in range(steps):
        batch = torch.randint(len(x), (min(len(x), 512),))
        opt.zero_grad(set_to_none=True)
        value = loss(batch)
        value.backward()
        opt.step()
    with torch.no_grad():
        ratio = loss(slice(None)).item()
        if not np.isfinite(ratio):
            raise FloatingPointError("Nonfinite graph training loss")
        arrays = dict(scale=ae.decoder.latent_scale.numpy())
        for j, layer in enumerate((net[0], net[2], net[4])):
            arrays[f"w{j}"] = layer.weight.numpy()
            arrays[f"b{j}"] = layer.bias.numpy()
        sample = z[::max(len(z)//32, 1)][:32]
        raw = ae.decoder.raw_decode(sample)-ae.decoder.raw_decode(sample[:1]*0)
        meta = dict(architecture="ot_mhd_ae.model.PODGraphAutoencoder", revision=REVISION,
                    train=list(indices), patch=patch, rank=rank, correction=correction, hidden=hidden,
                    stride=stride, samples=len(x), seed=seed, steps=steps, torch=str(torch.__version__),
                    training_correction_mse_ratio=ratio, offline_seconds=perf_counter()-started)
    if provenance is not None:
        meta["target"] = provenance
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"p{patch}_r{rank}"
    basis.save(stem.with_suffix(".pod.npz"))
    np.savez(stem.with_suffix(".graph.npz"), **arrays, meta=json.dumps(meta))
    from ot_graph import Graph
    graph = Graph.load(stem.with_suffix(".graph.npz"))
    decoded = graph.lift(sample.numpy()) @ basis.basis.T
    np.testing.assert_allclose(decoded, raw[:, :5].reshape(len(sample), -1).numpy(),
                               rtol=1e-11, atol=1e-11)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("results/vortex512"))
    parser.add_argument("--out", type=Path, default=Path("results/pareto/models"))
    parser.add_argument("--train", type=int, nargs="+", default=[0, 120])
    parser.add_argument("--patches", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--rank", type=int, default=20)
    parser.add_argument("--correction", type=int, default=20)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--seed", type=int, default=721)
    args = parser.parse_args()
    torch.set_num_threads(1)
    cls = load_architecture(args.archive)
    for p in args.patches:
        train(cls, args.root, args.out, args.train, p, args.rank, args.correction, args.hidden,
              args.steps, args.stride, args.seed)
