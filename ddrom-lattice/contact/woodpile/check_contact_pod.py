"""Reconstruct every local enrichment and recheck contact equilibrium independently."""

import argparse
from pathlib import Path
import json
import numpy as np
from finite_report import Surface, audit, load_response
from finite import OUT, GRID, Specimen, parallel_contact
from parallel_woodpile import workers
from simulate import ipc
from contact_pod import read, snapshots, choose, extend, sha, ROOT, MAX_COORDINATES
from contact_coupon import train, augment
from volume_pod import build
from volume_rule import apply
from woodpile_fast import FastSpecimen
from corner_guard import evaluate, START, LIMIT
import csv


def write_csv(file, rows):
    with open(file, "w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collision(m, u):
    col = ipc.NormalCollisions()
    y = (m.x + u.reshape(-1, 3))[m.nodes]
    col.build(m.cm, y, m.dhat)
    return col, y


def check_state(m, T, u, dual, row):
    np.testing.assert_allclose(T @ (T.T @ u), u, atol=1.0e-10, rtol=0)
    assert dual.min() >= 0
    np.testing.assert_allclose(
        4 * dual.sum(axis=1),
        [row["load_N"], row["support_N"]],
        atol=1.0e-10,
        rtol=1.0e-7,
    )
    col, y = collision(m, u)
    count, gap, pairs = parallel_contact(m, u, col)
    assert bool(count) == bool(row["parallel_stencils_in_quarter"])
    assert [list(p) for p in pairs] == row["pairs"]
    if count:
        np.testing.assert_allclose(
            gap, row["minimum_parallel_gap_mm"], atol=1.0e-12, rtol=0
        )
    f = m.material(u, False)[1]
    _, fg, _ = evaluate(m, u, row["travel_mm"])
    if fg is not None:
        f += fg
    if len(col):
        f[m.dofs] += m.B.gradient(col, m.cm, y)
    f[3 * m.nodes + 2] += dual[0] - dual[1]
    rel = np.linalg.norm(T.T @ f) / max(1.0, dual[0].sum())
    assert rel < 2.05e-7, (row["strain"], rel)
    return float(rel), float(np.linalg.norm(f[m.free]))


def sampled_model():
    m = FastSpecimen(8, None, None, condense=False)
    m.guard_enabled = True
    a = apply(8, dict(np.load(ROOT / "eqp_all.npz")))
    m.rule = m.full_weights * a
    m.rule *= (m.full_weights.sum(1) / m.rule.sum(1))[:, None]
    u = np.zeros(m.x.size)
    K = m.body.eval(u)[2]
    m.body.w = m.rule
    m.correction = (K - m.body.eval(u)[2]).tocsr()
    return m


def subspace_error(A, B):
    assert A.shape == B.shape
    np.testing.assert_allclose(A.T @ A, np.eye(A.shape[1]), atol=1.0e-9)
    return float(np.linalg.norm(A - B @ (B.T @ A)))


def verify(root, stop=0.5):
    assert GRID == "uniform2"
    ipc.set_num_threads(workers(4))
    root = root.resolve()
    folder = root / "ddfem8"
    cfg = read(root / "protocol.json")
    source = ROOT / cfg["shared_prefix"]["source"]
    base = read(source / "protocol.json")
    hist = read(folder / "history.json")
    ref = OUT / "condensed/guarded"
    spec = read(ref / "protocol.json")
    assert sha(ref / "fem8/history.json") == spec["full_control_history_sha256"]
    assert (
        cfg["grid"] == spec["grid"] == GRID
        and cfg["guard_after"] == spec["guard_after"] == START
    )
    assert cfg["guard_limit"] == spec["guard_limit"] == LIMIT
    assert cfg["requested_strains"] == spec["requested_strains"]
    assert cfg["basis_sha256"] == base["basis_sha256"] == sha(ROOT / "all.npz")
    assert cfg["rule_sha256"] == base["rule_sha256"] == sha(ROOT / "eqp_all.npz")
    assert cfg["ranks"] == base["ranks"] and max(cfg["training_sizes"]) < 8
    assert cfg["direct"] and cfg["guard"] and not cfg["full_rule"]
    assert stop in spec["requested_strains"]
    spec["requested_strains"] = [s for s in spec["requested_strains"] if s <= stop]
    prefix = cfg["shared_prefix"]["through"]
    old = read(source / "ddfem8/history.json")
    n = sum(r["strain"] <= prefix for r in old["states"])
    assert hist["states"][:n] == old["states"][:n]
    for i in range(n):
        for stem in ("u", "dual"):
            name = f"{stem}{i:03d}.npy"
            assert sha(folder / name) == sha(source / "ddfem8" / name)
    assert sha(folder / "onset.json") == sha(source / "ddfem8/onset.json")
    onset = read(folder / "onset.json")
    assert onset["bracket"][1] < prefix and onset["states"][-1]["pairs"] == [[3, 5]]
    basis = dict(np.load(ROOT / "all.npz"))
    T, B = build(8, basis, cfg["ranks"])
    if cfg.get("late_coupon"):
        assert cfg["contact_basis_sha256"] == sha(ROOT / "contact_modes.npz")
        extra, inputs = train(basis, cfg["ranks"])
        assert inputs == read(ROOT / "contact_modes.json")["samples"]
        saved = dict(np.load(ROOT / "contact_modes.npz"))
        assert set(saved) == set(extra)
        for key, A in saved.items():
            assert subspace_error(A, extra[key]) < 1.0e-7
        basis, ranks = augment(basis, cfg["ranks"], saved)
        assert ranks == cfg["augmented"]
    else:
        assert cfg["augmented"] == base["augmented"]
    phase = hist["phase_totals_s"]
    switch = phase["enriched_after"]
    assert switch == old["phase_totals_s"]["enriched_after"]
    updates = {entry["index"]: entry for entry in phase["corrections"]}
    m = sampled_model()
    assert np.count_nonzero(m.rule) == cfg["retained"]
    refreshed = False
    records = []
    for i, row in enumerate(hist["states"]):
        s = row["strain"]
        if s > stop:
            break
        if s > switch and not refreshed:
            T, B = build(8, basis, cfg["augmented"])
            refreshed = True
        angle = 0.0
        if i in updates:
            event = updates[i]
            assert event["strain"] == s
            with np.load(root / f"update{i:03d}.npz") as file:
                u = file["u"]
                m.dual = file["dual"]
                adds = {k: file[k] for k in file if k.isdigit()}
            m.T = T
            X, f, c, meta = snapshots(
                m, u, row["travel_mm"], collision(m, u)[0], cfg["sweeps"]
            )
            choices = choose(
                B,
                X,
                f,
                c,
                min(cfg["mode_budget"], MAX_COORDINATES - T.shape[1]),
                cfg["per_block"],
            )
            assert set(choices) == set(adds)
            angle = max(subspace_error(A, choices[k]) for k, A in adds.items())
            assert angle < 1.0e-6, (i, angle)
            np.testing.assert_allclose(
                meta["residual_N"], event["residual_N"], rtol=1.0e-7
            )
            assert meta["reduced_N"] / max(1.0, m.dual[0].sum()) < max(
                2.05e-7, cfg.get("probe_tol", 0) * 1.001
            )
            T, B = extend(B, adds, m.x)
            assert T.shape[1] == event["coordinates"]
        v = np.load(folder / f"u{i:03d}.npy").ravel()
        dual = np.load(folder / f"dual{i:03d}.npy")
        rel, unresolved = check_state(m, T, v, dual, row)
        records.append(
            dict(
                strain=s,
                coordinates=T.shape[1],
                equilibrium_residual=rel,
                nodal_residual_N=unresolved,
                added=updates.get(i, {}).get("modes", 0),
                rebuilt_subspace_error=angle,
            )
        )
        if i in updates:
            print(root.name, records[-1], flush=True)
    if stop == 0.5:
        assert T.shape[1] == hist["coordinates"]
    model = Specimen(8)
    model.guard_enabled = True
    surface = Surface(model)
    a, fem = audit(ref / "fem8", model, surface, independent_search=True, endpoint=stop)
    b, rom = audit(
        folder,
        model,
        surface,
        T,
        lambda u: m.material(u, False)[1],
        independent_search=True,
        endpoint=stop,
    )
    rows, error = load_response(a, b, spec, model.x)
    metrics = dict(
        through=stop,
        curve_error=error,
        final_field_error=rows[-1]["displacement_relative_error"],
        max_force_error=max(abs(r["force_relative_error"] or 0) for r in rows),
        speedup=fem["online_s"] / rom["online_s"],
        peak_reassembled_residual=max(r["equilibrium_residual"] for r in records),
        peak_rebuild_error=max(r["rebuilt_subspace_error"] for r in records),
        onset=onset["bracket"],
        first_pairs=onset["states"][-1]["pairs"],
        final_modes=T.shape[1],
    )
    summary = dict(metrics=metrics, fem=fem, rom=rom, matched=rows, checks=records)
    tag = "contact" if stop == 0.5 else f"contact_{stop:g}"
    (root / f"{tag}.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_csv(root / f"{tag}_loads.csv", rows)
    write_csv(root / f"{tag}_checks.csv", records)
    print(metrics, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--stop", type=float, default=0.5)
    opts = p.parse_args()
    verify(opts.root, opts.stop)
