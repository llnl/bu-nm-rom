"""Fit shared local POD graphs and an optional second POD of patch coordinates."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from vortex_native import NativeCase
from ot_graph import Graph
from ot_patches import fit_patch_pod
from train_ot_graph import REVISION, load_architecture, prepare


TRAIN = [0, 10, 110, 120]
EXTENDED = [0, 5, 10, 55, 59, 65, 110, 115, 120]
PLAN = {8: (12, 24), 16: (24, 48), 32: (48, 80)}
# activation, depth, hidden width, fraction of active last-layer weights
VARIANTS = {"silu2": ("silu", 2, 64, 1.), "tanh1": ("tanh", 1, 48, 1.),
            "sparse": ("silu", 1, 64, .25), "sigmoid3": ("sigmoid", 3, 48, 1.),
            "band": ("tanh", 1, 96, .5)}


def train_net(ae, z, y, basis, folder, name, steps, meta):
    activation, depth, width, fraction = VARIANTS[name]
    act = {"tanh": nn.Tanh, "sigmoid": nn.Sigmoid, "silu": nn.SiLU}[activation]
    torch.manual_seed(meta["seed"])
    layers = []
    for j in range(depth):
        layers.extend([nn.Linear(z.shape[1] if j == 0 else width, width), act()])
    layers.append(nn.Linear(width, y.shape[1]))
    net = ae.decoder.mlp = nn.Sequential(*layers).double()
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    # Each output reads an overlapping contiguous band of hidden units.
    span = int(round(width*fraction))
    starts = torch.linspace(0, width-span, y.shape[1]).round().long()
    offset = torch.arange(width)[None, :] - starts[:, None]
    mask = (offset >= 0) & (offset < span)
    x = z / ae.decoder.latent_scale
    rms = y.square().mean(0).sqrt()
    target = y/rms
    zero = x[:1]*0
    opt = torch.optim.Adam(net.parameters(), lr=.003)
    for _ in range(steps):
        batch = torch.randint(len(x), (512,))
        opt.zero_grad(set_to_none=True)
        loss = (net(x[batch])-net(zero)-target[batch]).square().mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            net[-1].weight.mul_(mask)
    with torch.no_grad():
        net[-1].weight.mul_(rms[:, None])
        net[-1].bias.mul_(rms)
        mse = ((net(x)-net(zero)-y).square().mean()/y.square().mean()).item()
        if not np.isfinite(mse):
            raise FloatingPointError("Training failed")
        info = dict(meta, activation=activation, depth=depth, hidden=width, mask=fraction,
                    name=name, steps=steps, training_correction_mse_ratio=mse)
        arrays = dict(scale=ae.decoder.latent_scale.numpy(), meta=json.dumps(info))
        for i, layer in enumerate(net[::2]):
            arrays[f"w{i}"], arrays[f"b{i}"] = layer.weight.numpy(), layer.bias.numpy()
        path = folder/f"{name}.npz"
        np.savez(path, **arrays)
        sample = z[::max(len(z)//32, 1)][:32]
        export = Graph.load(path).lift(sample.numpy()) @ basis.basis.T
        expected = ae.decoder.raw_decode(sample)-ae.decoder.raw_decode(sample[:1]*0)
        np.testing.assert_allclose(export, expected[:, :5].flatten(1).numpy(), atol=1e-11, rtol=1e-11)
    return mse


def fit(archive, root, output, steps, patches, frames, correction, seed, extended=False):
    torch.set_num_threads(1)
    architecture = load_architecture(archive)
    train = EXTENDED if extended else TRAIN
    for p in patches:
        ranks = (max(PLAN[p]),) if extended else PLAN[p]
        refs = [NativeCase(root/("vortex512" if i in (0, 120) else "hyper/data"),
                           1, i, 512, p, frames+1) for i in train]
        for case in refs:
            case.check_initial()
        basis = fit_patch_pod(refs, max(ranks)+correction, stride=1)
        for r in ranks:
            torch.manual_seed(seed)
            pod = basis.truncate(r+correction)
            folder = output/f"p{p}_r{r}"
            folder.mkdir(parents=True, exist_ok=True)
            pod.save(folder/"pod.npz")
            ae, z, y = prepare(architecture, pod, refs, r, 64, 1, seed)
            # Make each training time contribute the same weight per unit elapsed time.
            snapshots = z.numpy().reshape(len(train)*frames, -1)
            snapshots = snapshots / np.tile(np.arange(1, frames+1), len(train))[:, None]
            _, singular, vt = np.linalg.svd(snapshots, full_matrices=False)
            np.savez(folder/"spatial.npz", modes=vt.T.copy(), singular=singular)
            info = dict(architecture="ot_mhd_ae.model.PODGraphAutoencoder", revision=REVISION,
                        patch=p, rank=r, train=train, frames=frames, seed=seed, correction=correction,
                        samples=len(z), torch=str(torch.__version__))
            (folder/"training.json").write_text(json.dumps(info, indent=2)+"\n")
            for variant in VARIANTS:
                mse = train_net(ae, z, y, pod, folder, variant, steps, info)
                print(folder, variant, round(mse, 5), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/hyper/models"))
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--extended", action="store_true", help="Nine training cases at higher ranks")
    parser.add_argument("--frames", type=int, default=6, choices=range(1, 11))
    parser.add_argument("--patches", type=int, nargs="+", choices=list(PLAN), default=list(PLAN))
    parser.add_argument("--correction", type=int, default=12)
    parser.add_argument("--seed", type=int, default=721)
    fit(**vars(parser.parse_args()))
