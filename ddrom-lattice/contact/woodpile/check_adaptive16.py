"""Compare the 16-pitch adaptive run with FEM, replay POD updates and audit equilibrium."""

import argparse
from pathlib import Path

import numpy as np
from finite import GRID, mesh, parallel_contact
from corner_guard import evaluate
from finite_report import Surface, load_response
from simulate import PITCH
from check_contact_pod import write_csv, collision, subspace_error
from contact_pod import snapshots, choose, extend
from adaptive16 import Adaptive16, update_file
from transfer16 import (
    TARGET,
    compare_inputs,
    save,
    FILES,
    build,
    apply,
    PackedModel,
    check_start,
    paths,
    STEP,
    N,
    ROOT,
    full_model,
    source,
    transfer,
    read,
    ipc,
    sha,
)


def check_kernel():
    """Test the packed projection against explicit Galerkin products on a coupon."""
    from volume_direct import check_offsets
    from woodpile_fast import FastSpecimen

    cfg = source()
    T, blocks = build(2, dict(np.load(ROOT / FILES["basis"])), cfg["ranks"])
    mask = apply(2, dict(np.load(ROOT / FILES["rule"])))
    m = PackedModel(2, T, blocks, mask, True)
    q = np.random.default_rng(173).normal(0, 0.00002, T.shape[1])
    u = T @ q
    W, f, K, J = FastSpecimen.material(m, u, True)
    V, g, B, j = m.material(u, True, q=q)
    np.testing.assert_allclose([W, J], [V, j], rtol=1e-10)
    G, R = T.T @ f, T.T @ (K @ T)
    force = np.linalg.norm(G - g) / np.linalg.norm(G)
    tangent = np.linalg.norm((B.csr() - R).data) / np.linalg.norm(R.data)
    assert max(force, tangent) < 1e-10
    check_offsets(contact_entries=2**31 - 1)
    try:
        check_offsets(contact_entries=2**31)
    except OverflowError:
        pass
    else:
        raise AssertionError("Accepted overflowing block offsets")
    return dict(force=force, tangent=tangent)


def check_path(folder, m, surface, stop, T=None, *, after=None, basis_at=None):
    hist = read(folder / "history.json")
    assert hist["pitches"] == N and hist["grid"] == GRID
    assert hist["quarter_elements"] == len(m.e)
    assert hist["quarter_free_dofs"] == len(m.free)
    if basis_at is None:
        assert hist["coordinates"] == (len(m.free) if T is None else T.shape[1])
    stats = []
    for i, r in enumerate(hist["states"]):
        s = r["strain"]
        if s > stop:
            break
        if after is not None and s <= after:
            continue
        if basis_at is not None:
            T = basis_at(i, r)
        U = np.load(folder / f"u{i:03d}.npy")
        u = U.ravel()
        dual = np.load(folder / f"dual{i:03d}.npy")
        assert dual.min() >= 0
        y = m.x + U
        assert (m.bounds(y)[0] > 0).all()
        points = surface.points(y)
        assert not ipc.has_intersections(surface.cm, points[surface.nodes])
        np.testing.assert_allclose(
            [y[:, 2].min(), y[:, 2].max()], [0, m.height * (1 - s)], rtol=0, atol=2.2e-8
        )
        np.testing.assert_allclose(
            4 * dual.sum(axis=1), [r["load_N"], r["support_N"]], rtol=1e-7, atol=1e-10
        )
        assert abs(r["load_N"] - r["support_N"]) <= 5e-5 * max(1, r["load_N"])
        if T is not None:
            np.testing.assert_allclose(T @ (T.T @ u), u, rtol=0, atol=1e-10)
        col = ipc.NormalCollisions()
        col.build(m.cm, y[m.nodes], m.dhat)
        count, gap, pairs = parallel_contact(m, u, col)
        assert [list(p) for p in pairs] == r["pairs"]
        assert bool(count) == bool(r["parallel_stencils_in_quarter"])
        if count:
            assert gap > 0
            np.testing.assert_allclose(
                gap, r["minimum_parallel_gap_mm"], rtol=0, atol=1e-12
            )
        # Independent nodal force calculation, including actual plane multipliers.
        f = m.material(u, False)[1]
        guard_energy, fg, _ = evaluate(m, u, r["travel_mm"])
        assert np.isfinite(guard_energy)
        if fg is not None:
            f += fg
        if len(col):
            f[m.dofs] += m.B.gradient(col, m.cm, y[m.nodes])
        f[3 * m.nodes + 2] += dual[0] - dual[1]
        projected = f[m.free] if T is None else T.T @ f
        residual = float(np.linalg.norm(projected) / max(1, dual[0].sum()))
        assert residual < 2.05e-7, (folder, s, residual)
        stats.append(
            dict(
                strain=s,
                residual=residual,
                parallel_pairs=pairs,
                minimum_parallel_gap_mm=gap,
                min_J_bound=r["min_J_bound"],
                guard_energy=float(guard_energy),
                surface_intersections=0,
            )
        )
    if basis_at is not None and hist["states"][-1]["strain"] == stop:
        assert T.shape[1] == hist["coordinates"]
    assert stats[-1]["strain"] == stop
    return stats


def event(rows):
    for i, r in enumerate(rows):
        if r["parallel_stencils_in_quarter"]:
            assert i > 0
            return dict(
                last_open=rows[i - 1]["strain"],
                first_loaded=r["strain"],
                pairs=r["pairs"],
            )
    return None


def summarize(root, stop, *, adaptive):
    # This mode also works while a solver is between load increments.
    cfg = source()
    paths = [root / "fem16", adaptive / "ddfem16"]
    full, reduced = [read(path / "history.json") for path in paths]
    schedules = [full["states"], reduced["states"]]
    for h in (full, reduced):
        assert h["pitches"] == N and h["grid"] == cfg["grid"]
        assert np.all(np.diff([r["strain"] for r in h["states"]]) > 0)
        assert np.all(np.diff([r["online_s"] for r in h["states"]]) > 0)
    limit = min(s[-1]["strain"] for s in schedules)
    levels = [
        s
        for s in cfg["requested_strains"]
        if s <= (stop if stop is not None else limit)
    ]
    if not levels or (stop is not None and (levels[-1] != stop or stop > limit)):
        raise ValueError(f"Last shared level is {limit:g}")
    fields = []
    for path, states in zip(paths, schedules):
        fields.append(
            {
                r["strain"]: (r, np.load(path / f"u{i:03d}.npy", mmap_mode="r"))
                for i, r in enumerate(states)
                if r["strain"] in levels
            }
        )
    x = mesh(N)[0]
    rows, curve = load_response(*fields, dict(requested_strains=levels), x)
    probes = [
        np.flatnonzero((x[:, 2] < 1e-9) & np.isclose(x[:, 1], j * PITCH))
        for j in range(1, N // 2 + 1)
    ]
    assert all(len(p) for p in probes)
    first = read(root / "base/protocol.json")
    fs = full["model_setup_s"]
    rs = reduced["model_setup_s"] + first["transfer_s"]
    for i, r in enumerate(rows):
        s = r["strain"]
        prev = rows[i - 1] if i else None
        for name, values, path in zip(("fem", "ddfem"), fields, schedules):
            a = values[s][0]
            # The first accepted state after a cut includes discarded Newton work.
            # A strain interval may contain additional accepted substeps.
            steps = [
                v
                for v in path
                if (prev is None or v["strain"] > prev["strain"]) and v["strain"] <= s
            ]
            assert steps and steps[-1]["strain"] == s
            r[name + "_interval_s"] = r[name + "_s"] - (
                prev[name + "_s"] if prev else 0
            )
            r[name + "_evaluations"] = sum(v["newton_evaluations"] for v in steps)
            r[name + "_extra_steps"] = len(steps) - 1
            r[name + "_pairs"] = " ".join(f"{u}-{v}" for u, v in a["pairs"])
            r[name + "_gap_um"] = (
                None
                if a["minimum_parallel_gap_mm"] is None
                else 1000 * a["minimum_parallel_gap_mm"]
            )
            r[name + "_stencils"] = a["parallel_stencils_in_quarter"]
            for j, p in enumerate(probes, 1):
                # Signed lateral displacement of the material line that was
                # centered on the bottom of this filament before compression.
                r[f"{name}_row{j}_dy_mm"] = float(values[s][1][p, 1].mean())
        phases = reduced["phase_totals_s"]
        r["coordinates"] = max(
            [phases["initial_coordinates"]]
            + [a["coordinates"] for a in phases["corrections"] if a["strain"] <= s]
        )
        r["speedup"] = r["fem_s"] / r["ddfem_s"]
        r["with_setup"] = (fs + r["fem_s"]) / (rs + r["ddfem_s"])
        F, G = np.array([[a["fem_N"], a["ddfem_N"]] for a in rows[: i + 1]]).T
        r["curve_error"] = (
            float(np.linalg.norm(F - G) / np.linalg.norm(F)) if s else None
        )
    assert abs(curve - rows[-1]["curve_error"]) < 1e-13
    drops = {}
    work = {}
    for name in ("fem", "ddfem"):
        neval = sum(r[name + "_evaluations"] for r in rows)
        work[name] = dict(
            evaluations=neval,
            seconds_per_evaluation=rows[-1][name + "_s"] / neval,
            extra_steps=sum(r[name + "_extra_steps"] for r in rows),
        )
        drops[name] = [
            dict(
                start=a["strain"],
                end=b["strain"],
                delta_N=b[name + "_N"] - a[name + "_N"],
            )
            for a, b in zip(rows, rows[1:])
            if b[name + "_N"] < a[name + "_N"]
        ]
    summary = dict(
        pitches=N,
        work=work,
        training_sizes=cfg["training_sizes"],
        through=levels[-1],
        prescribed_count=len(rows),
        endpoint=rows[-1],
        load_drops=drops,
        setup_s=dict(fem=fs, ddfem=rs),
        switch=reduced["phase_totals_s"].get("enriched_after"),
        switch_cost_s=reduced["phase_totals_s"].get("switch_s"),
        contact={
            name: event([r for r in path if r["strain"] <= levels[-1]])
            for name, path in zip(("fem", "ddfem"), schedules)
        },
        max_load_error=max(abs(r["force_relative_error"]) for r in rows[1:]),
        worst_level=max(rows[1:], key=lambda r: abs(r["force_relative_error"]))[
            "strain"
        ],
        max_field_error=max(r["displacement_relative_error"] for r in rows[1:]),
    )
    # Report both sides of a difficult transition without trying to infer
    # individual rejected-step timings from accepted checkpoints.
    outside = [r for r in rows if r["fem_extra_steps"] == r["ddfem_extra_steps"] == 0]
    summary["subdivided_intervals"] = [
        [a["strain"], b["strain"]]
        for a, b in zip(rows, rows[1:])
        if b["fem_extra_steps"] or b["ddfem_extra_steps"]
    ]
    summary["speedup_outside_subdivided_intervals"] = sum(
        r["fem_interval_s"] for r in outside
    ) / sum(r["ddfem_interval_s"] for r in outside)
    return rows, summary


def audit_onset(root, name, m, surface, T=None):
    init, history = check_start(root, name)
    _, folder = paths(root, name)
    bracket = read(folder / "bracket.json")
    a, b = history["states"][-2:]
    assert a["strain"] == bracket["open"] and b["strain"] == bracket["loaded"]
    assert b["pairs"] == bracket["pairs"] and not a["pairs"] and b["pairs"]
    assert 0 < b["strain"] - a["strain"] <= STEP + 1e-10
    checks = check_path(folder, m, surface, b["strain"], T, after=init["open"])
    assert all(not r["parallel_pairs"] for r in checks[:-1])
    return checks


def report(root, reference=TARGET):
    rows, summary = summarize(reference, 0.50, adaptive=root)
    cfg = read(root / "protocol.json")
    hist = read(root / "ddfem16/history.json")
    phase = hist["phase_totals_s"]
    end = rows[-1]
    assert [r["strain"] for r in rows] == source()["requested_strains"]
    F, G = np.array([[r["fem_N"], r["ddfem_N"]] for r in rows]).T
    np.testing.assert_allclose(
        np.linalg.norm(G - F) / np.linalg.norm(F),
        end["curve_error"],
        atol=1e-13,
        rtol=0,
    )
    summary["onset"] = {
        key: read(reference / f"onset_{folder}/bracket.json")
        for key, folder in (("fem", "fem16"), ("ddfem", "base"))
    }
    summary["max_field_level"] = max(
        rows[1:], key=lambda r: r["displacement_relative_error"]
    )["strain"]
    summary["speedup_including_onset_and_setup"] = (
        end["fem_s"] + summary["setup_s"]["fem"] + summary["onset"]["fem"]["extra_s"]
    ) / (
        end["ddfem_s"]
        + summary["setup_s"]["ddfem"]
        + summary["onset"]["ddfem"]["extra_s"]
    )
    # Remove a whole common interval on both sides rather than estimating the
    # unsuccessful FEM attempt from a cumulative checkpoint.
    outside = [r for r in rows if not r["fem_extra_steps"]]
    summary["speedup_excluding_fem_split_interval"] = sum(
        r["fem_interval_s"] for r in outside
    ) / sum(r["ddfem_interval_s"] for r in outside)
    summary["target_met"] = end["curve_error"] < 0.02 and end["speedup"] >= 5
    summary["adaptive"] = dict(
        initial=phase["initial_coordinates"],
        contact=cfg["coordinates"],
        updates=len(phase["corrections"]),
        final=hist["coordinates"],
        added=sum(e["modes"] for e in phase["corrections"]),
        prefix_online_s=phase["prefix_online_s"],
        reconstruction_s=phase.get("reconstruction_s", 0),
        trials=[phase[k] for k in ("roll_trial", "late_trial") if k in phase],
    )
    assert summary["adaptive"]["added"] + cfg["coordinates"] == hist["coordinates"]
    print(
        "Matched levels",
        len(rows),
        "curve error",
        end["curve_error"],
        "speedup",
        end["speedup"],
        "outside FEM split",
        summary["speedup_excluding_fem_split_interval"],
        flush=True,
    )
    write_csv(root / "loads.csv", rows)
    return summary


def verify(root, reference=TARGET):
    cfg = read(root / "protocol.json")
    src = reference / "base"
    dd = root / "ddfem16"
    hist = read(dd / "history.json")
    base = read(src / "history.json")
    phase = hist["phase_totals_s"]
    prefix = cfg["prefix_length"]
    assert sha(src / "history.json") == cfg["prefix_source"]
    assert hist["states"][:prefix] == base["states"][:prefix]
    assert phase["prefix_online_s"] == base["states"][prefix - 1]["online_s"]
    assert (
        not any(r["pairs"] for r in hist["states"][: prefix - 1])
        and hist["states"][prefix - 1]["pairs"]
    )
    assert phase["switch_s"] > 0 and phase["switch_max_change_mm"] < 1e-10
    for j in range(prefix):
        for field in ("u", "dual"):
            name = f"{field}{j:03d}.npy"
            assert sha(src / name) == sha(dd / name)
    for event in (phase.get("roll_trial"), phase.get("late_trial")):
        if event and event["accepted"]:
            assert event["energy"] < event["original_energy"]
    kernel = check_kernel()
    m = full_model(N)
    surface = Surface(m)
    full = check_path(reference / "fem16", m, surface, 0.5)
    fine_fem = audit_onset(reference, "fem16", m, surface)
    print("Reassembled FEM and checked contact onset", len(full), flush=True)
    frozen = source()
    T, B, mask, info = transfer(frozen, "base")
    compare_inputs(read(src / "protocol.json"), info)
    # Independent nodal assembly, without the packed reduced material kernel.
    m.rule = m.full_weights * mask
    m.rule *= (m.full_weights.sum(1) / m.rule.sum(1))[:, None]
    z = np.zeros(m.x.size)
    K = m.body.eval(z)[2]
    m.body.w = m.rule
    m.correction = (K - m.body.eval(z)[2]).tocsr()
    del K
    fine_dd = audit_onset(reference, "base", m, surface, T)
    checks = []

    def basis_at(i, row):
        nonlocal T, B
        if i == prefix:
            T, B, other, contact = transfer(frozen, "contact")
            np.testing.assert_array_equal(other, mask)
            compare_inputs(cfg, contact)
        s = row["strain"]
        events = [a for a in phase["corrections"] if a["index"] == i]
        for repeat, event in enumerate(events):
            assert s == event["strain"] and repeat == event.get("pass_index", 0)
            with np.load(root / update_file(event)) as f:
                u = f["u"]
                m.dual = f["dual"]
                added = {k: f[k] for k in f.files if k.isdigit()}
            m.T = T
            np.testing.assert_allclose(T @ (T.T @ u), u, rtol=0, atol=1e-10)
            late = s > cfg.get("late_from", 0.5)
            dense = s > cfg.get("dense_from", 0.5)
            sweeps = cfg["dense_sweeps"] if dense else cfg["sweeps"]
            rank = cfg["dense_rank"] if dense else cfg["per_block"]
            budget = (
                cfg["late_budget"]
                if late
                else cfg["dense_budget"]
                if dense
                else cfg["mode_budget"]
            )
            X, f, c, meta = snapshots(
                m, u, row["travel_mm"], collision(m, u)[0], sweeps
            )
            expected = choose(
                B, X, f, c, min(budget, Adaptive16.coordinate_limit - T.shape[1]), rank
            )
            assert expected.keys() == added.keys()
            angle = max(subspace_error(A, expected[k]) for k, A in added.items())
            assert angle < 1e-6, (s, angle)
            np.testing.assert_allclose(
                meta["residual_N"], event["residual_N"], rtol=1e-7
            )
            relative = meta["reduced_N"] / max(1.0, m.dual[0].sum())
            assert relative < max(2.05e-7, cfg["probe_tol"] * 1.001), (s, relative)
            assert sum(a.shape[1] for a in added.values()) == event["modes"]
            T, B = extend(B, added, m.x)
            assert T.shape[1] == event["coordinates"]
            checks.append(
                dict(
                    strain=s,
                    pass_index=repeat,
                    projected_probe=relative,
                    subspace_error=angle,
                    coordinates=T.shape[1],
                    modes=event["modes"],
                    blocks=len(added),
                )
            )
            print(
                "Replayed", s, repeat, T.shape[1], "subspace error", angle, flush=True
            )
        return T

    rom = check_path(dd, m, surface, 0.5, basis_at=basis_at)
    assert len(checks) == len(phase["corrections"])
    groups = dict(fem=full, ddfem=rom, fem_onset=fine_fem, ddfem_onset=fine_dd)
    save(root / "audit.json", dict(states=groups, updates=checks, kernel=kernel))
    stats = {
        k: dict(
            count=len(g),
            max_residual=max(r["residual"] for r in g),
            min_J=min(r["min_J_bound"] for r in g),
            intersections=sum(r["surface_intersections"] for r in g),
        )
        for k, g in groups.items()
    }
    stats["max_subspace_error"] = max(c["subspace_error"] for c in checks)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "adaptive16_run")
    parser.add_argument("--reference", type=Path, default=TARGET)
    parser.add_argument(
        "--require-targets",
        action="store_true",
        help="Also fail if the measured error or speed misses the benchmark goal",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Checks require Python assertions")
    ipc.set_num_threads(read(args.root / "protocol.json").get("ipc_threads", 4))
    summary = report(args.root, args.reference)
    summary["checks"] = verify(args.root, args.reference)
    save(args.root / "summary.json", summary)
    print(summary["checks"])
    if not summary["target_met"]:
        if args.require_targets:
            raise SystemExit("One or both performance targets missed on this run")
        print("One or both performance targets missed on this run")
