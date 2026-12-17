"""Check both published 16 × 16 paths without starting a nonlinear solve."""

import numpy as np
from PIL import Image
from check import check_inputs, check_assembly
from finite import mesh
from show_adaptive16 import ARCHIVE, load_table, column
from transfer16 import N, read
from volume_rule import apply


def check_record(folder, levels, fem):
    summary = read(folder / "summary.json")
    audits = read(folder / "audit.json")
    protocol = read(folder / "protocol.json")
    assert protocol["pitches"] == N and protocol["training_sizes"] == [2, 4, 6]
    assert protocol["requested_strains"] == levels
    dd = read(folder / "ddfem_history.json")
    rows = load_table(folder / "loads.csv")
    np.testing.assert_array_equal(column(rows, "strain"), levels)
    for name, history in (("fem", fem), ("ddfem", dd)):
        states = history["states"]
        ix = {r["strain"]: r for r in states}
        assert np.all(np.diff([r["online_s"] for r in states]) > 0)
        for key, field in (("N", "load_N"), ("s", "online_s")):
            np.testing.assert_allclose(
                column(rows, name + "_" + key),
                [ix[s][field] for s in levels],
                rtol=1e-12,
            )
        assert len(audits["states"][name]) == len(states)
        assert ix[0.5]["pairs"] == [[1, 3], [3, 5]]
        onset = read(
            folder / ("onset_fem16.json" if name == "fem" else "onset_base.json")
        )
        assert onset == summary["onset"][name] and onset["pairs"] == [[3, 5]]
        assert 0 < onset["loaded"] - onset["open"] <= 0.00125 + 1e-12
    for group in audits["states"].values():
        assert all(
            s["surface_intersections"] == 0
            and s["min_J_bound"] > 0
            and s["residual"] < 2.05e-7
            for s in group
        )
    updates = dd["phase_totals_s"]["corrections"]
    assert len(updates) == len(audits["updates"]) == 13
    assert max(a["subspace_error"] for a in audits["updates"]) < 1e-6
    assert (
        dd["coordinates"]
        == protocol["coordinates"] + sum(e["modes"] for e in updates)
        == 167014
    )
    F, G = column(rows, "fem_N"), column(rows, "ddfem_N")
    err = np.linalg.norm(G - F) / np.linalg.norm(F)
    speed = column(rows, "fem_s")[-1] / column(rows, "ddfem_s")[-1]
    end = summary["endpoint"]
    np.testing.assert_allclose(
        [err, speed], [end["curve_error"], end["speedup"]], rtol=1e-12
    )
    assert summary["target_met"] == bool(err < 0.02 and speed >= 5)
    print(f"{folder.name}    {err:.3%} load-curve error    {speed:.3f}× speed-up")


def main():
    cfg, basis, rules = check_inputs()
    check_assembly(cfg, basis, rules)
    x, e, *_ = mesh(N)
    assert len(e) == 294912
    np.testing.assert_allclose(np.ptp(x, axis=0), [4.32, 4.32, 1.14])
    tile = x[e[: len(e) // (N * N)]].reshape(6, -1, 3)
    np.testing.assert_array_equal(
        np.ptp(tile[:, :, :2], axis=1).argmax(axis=1), [0, 1, 0, 1, 0, 1]
    )
    mask = apply(N, rules)
    assert mask.size == 2359296 and np.count_nonzero(mask) == 1760456
    levels = cfg["requested_strains"]
    fem = read(ARCHIVE / "fem_history.json")
    for folder in (ARCHIVE, ARCHIVE / "rerun"):
        check_record(folder, levels, fem)
    with np.load(ARCHIVE / "sections.npz") as d:
        np.testing.assert_array_equal(d["levels"], levels)
        np.testing.assert_array_equal(np.bincount(d["ply"]), [N * 96, N * 16] * 3)
        for key in ("fem", "ddfem"):
            q = (d["X"] + d[key])[:, d["faces"]]
            a, b = q[:, :, 2] - q[:, :, 0], q[:, :, 3] - q[:, :, 1]
            area = abs(a[:, :, 0] * b[:, :, 1] - a[:, :, 1] * b[:, :, 0]) / 2
            assert np.isfinite(area).all()
            for layer in range(6):
                assert (area[:, d["ply"] == layer].sum(axis=1) > 0).all()
    with Image.open(ARCHIVE / "compression.gif") as gif:
        assert gif.n_frames == len(levels)
    print("All six layers present at every matched load.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable all checks")
    main()
