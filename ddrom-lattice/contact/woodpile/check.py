"""Small regression test for the released inputs, projection, and recorded metrics."""

import csv
from hashlib import sha256
import json

import numpy as np

from finite import HERE, GRID, mesh
from volume_pod import build
from volume_rule import apply
from volume_block import DirectModel
from woodpile_fast import FastSpecimen
from refined_fem import factory


def check_inputs():
    model = HERE / "pretrained"
    cfg = json.loads((HERE / "schedule.json").read_text())
    for name, checksum in json.loads((model / "manifest.json").read_text()).items():
        path = (HERE if name == "schedule.json" else model) / name
        assert sha256(path.read_bytes()).hexdigest() == checksum, path
    assert GRID == "uniform2"
    basis = dict(np.load(model / "all.npz"))
    assert basis["sizes"].tolist() == [2, 4, 6]
    rules = dict(np.load(model / "eqp_all.npz"))
    x, e, *_ = mesh(8)
    assert len(e) == 73728
    np.testing.assert_allclose(np.ptp(x, axis=0), [2.16, 2.16, 1.14])
    # In one half-pitch tile, the longer in-plane extent identifies the filament axis.
    tile = x[e[: len(e) // 64]].reshape(6, -1, 3)
    np.testing.assert_array_equal(
        np.ptp(tile[:, :, :2], axis=1).argmax(axis=1), [0, 1, 0, 1, 0, 1]
    )
    mask = apply(8, rules)
    assert np.count_nonzero(mask) == 440104 and mask.size == 589824
    return cfg, basis, rules


def check_assembly(cfg, basis, rules):
    T, blocks = build(2, basis, cfg["ranks"])
    m = DirectModel(2, T, blocks, apply(2, rules), True)
    q = np.random.default_rng(173).normal(0, 0.00002, T.shape[1])
    u = T @ q
    W, f, K, J = FastSpecimen.material(m, u, True)
    V, g, B, j = m.material(u, True, q=q)
    np.testing.assert_allclose([W, J], [V, j], rtol=1e-10, atol=1e-13)
    G, R = T.T @ f, T.T @ (K @ T)
    force = np.linalg.norm(G - g) / np.linalg.norm(G)
    tangent = np.linalg.norm((B.csr() - R).data) / np.linalg.norm(R.data)
    assert max(force, tangent) < 1e-10, (force, tangent)
    full = factory(2)
    np.testing.assert_allclose(
        full.energy(u, 0), full.evaluate(u, 0, False)[0], rtol=1e-11
    )
    print(
        f"2 × 2 relative projection errors   force {force:.2e}   tangent {tangent:.2e}"
    )


def check_sections():
    """The selected material section must retain all six plies of each model."""
    from walkthrough import section_layers

    with np.load(HERE / "results" / "views.npz") as data:
        for n in (6, 8):
            t = f"section{n}_1"
            x, q = data[t + "_x"], data[t + "_q"]
            layer = section_layers(x, q)
            np.testing.assert_array_equal(np.bincount(layer), [96 * n, 16 * n] * 3)
            for suffix in ("", "_fem") if n == 8 else ("",):
                p = x + data[t + suffix] / 40000
                # Every layer retains visible cross-sectional area in every frame.
                quads = p[:, q]
                u = quads[:, :, 2] - quads[:, :, 0]
                v = quads[:, :, 3] - quads[:, :, 1]
                area = np.abs(u[:, :, 0] * v[:, :, 1] - u[:, :, 1] * v[:, :, 0]) / 2
                for i in range(6):
                    assert (area[:, layer == i].sum(axis=1) > 0).all()
    print("All six layers present in all training and comparison sections")


def check_measurements():
    out = HERE / "results"
    data = json.loads((out / "summary.json").read_text())
    with (out / "loads.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 20
    s, F, G = np.array(
        [[float(row[k]) for k in ("strain", "fem_N", "ddfem_N")] for row in rows]
    ).T
    np.testing.assert_allclose(s, data["levels"])
    error = np.linalg.norm(F - G) / np.linalg.norm(F)
    speed = float(rows[-1]["fem_s"]) / float(rows[-1]["ddfem_s"])
    np.testing.assert_allclose(
        [error, speed],
        [data["measurements"][k] for k in ("curve_error", "speedup")],
        rtol=1e-12,
    )
    for method, upper in [("fem", 0.2675), ("ddfem", 0.26875)]:
        onset = json.loads((out / f"onset_{method}.json").read_text())
        np.testing.assert_allclose(onset["bracket"], [upper - 0.00125, upper])
        assert onset["states"][-1]["pairs"] == [[3, 5]]
    print(f"Archived 8 × 8   load error {error:.3%}   online speed-up {speed:.3f}×")


if __name__ == "__main__":
    check_assembly(*check_inputs())
    check_sections()
    check_measurements()
