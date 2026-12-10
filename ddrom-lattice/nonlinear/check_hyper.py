"""Validate the sampled variational kernel and audit all points offline."""

import json
import numpy as np
from model import Cell, Geometry, Model, Material
from hyper import Hyper, ROOT, Rule


def check(optimized=False):
    method = "condensed" if optimized else "hyper"
    dest = ROOT / "condensed" if optimized else ROOT
    solver = Hyper
    if optimized:
        from condensed import Condensed

        solver = Condensed
    c = Cell()
    mat = Material(c)
    archive = np.load(ROOT / "rule.npz")
    w = archive["weights"]
    basis = archive["face"], archive["bubble"]
    report = json.loads((dest / "benchmark.json").read_text())
    assert np.count_nonzero(w) == report["fit"]["active"]
    rng = np.random.default_rng(71)
    u = rng.normal(size=(5, c.x.size)) * 4e-5
    exact = Rule(mat, np.ones_like(w))
    en, f, j = exact(u)
    linear = u @ c.k
    en0, f0, j0 = mat(u)
    np.testing.assert_allclose(en + 0.5 * (u * linear).sum(), en0, rtol=1e-12)
    np.testing.assert_allclose(f + linear, f0, atol=2e-11)
    np.testing.assert_allclose(j, j0, rtol=1e-13)
    g = Geometry(2, c)
    m = solver(g, c, basis, w)
    a = rng.normal(size=m.size) * 3e-5
    d = rng.normal(size=m.size) * 1e-4
    if optimized:
        # Exercise all three layer types and compare the two inverse actions.
        g3 = Geometry(3, c)
        fast = solver(g3, c, basis, w)
        old = Hyper(g3, c, basis, w)
        rhs = rng.normal(size=len(old.free))
        np.testing.assert_allclose(fast.lu(rhs), old.lu(rhs), atol=1e-11, rtol=1e-9)
        np.testing.assert_allclose(
            fast.coupling.toarray(), old.coupling.toarray(), atol=1e-8
        )
        v = rng.normal(size=old.size) * 2e-5
        en, f, j = fast.evaluate(v)
        en0, f0, j0 = old.evaluate(v)
        np.testing.assert_allclose([en, j], [en0, j0], rtol=1e-12)
        np.testing.assert_allclose(f, f0, rtol=1e-11, atol=1e-10)
        assert np.isinf(fast.evaluate(v * 1000)[0])
        try:
            fast.evaluate(v[:-1])
        except ValueError:
            pass
        else:
            raise AssertionError("accepted an incomplete state")
    h = 1e-5
    diff = (m.evaluate(a + h * d)[0] - m.evaluate(a - h * d)[0]) / (2 * h)
    np.testing.assert_allclose(diff, m.evaluate(a)[1] @ d, rtol=1e-7)
    # With all points, assembly, reaction and the entire trajectory must agree.
    dense = Model(g, c, basis)
    complete = solver(g, c, basis, np.ones_like(w))
    args = (np.ones(len(g.top)), [0.02, 0.04], 1e-10)
    ref, _ = dense.solve(*args)
    rec, _ = complete.solve(*args)
    delta = float(np.linalg.norm(ref - rec) / np.linalg.norm(ref))
    assert delta < 1e-9
    summary = dict(all_points_relative_difference=delta, tests={})
    for key, r in report["tests"].items():
        g = Geometry(int(key), c)
        m = Hyper(g, c, basis, w)
        fields = np.load(dest / f"fields_{key}.npz")
        audit = []
        for i, (state, row) in enumerate(
            zip(fields[method], r["steps"][method], strict=True)
        ):
            local = state[g.ids]
            np.testing.assert_allclose(
                state[3 * g.top + 2],
                row["strain"] * g.profile("eccentric") / 0.001,
                atol=1e-14,
            )
            np.testing.assert_allclose(
                state[np.r_[3 * g.bottom + 2, g.pins]], 0.0, atol=1e-14
            )
            # Reassemble independently from saved nodal states.
            corr, f, js = m.rule(local)
            lin = local @ c.k
            force = m.project(lin + f)
            np.testing.assert_allclose(js, row["min_J"], rtol=1e-11)
            np.testing.assert_allclose(
                corr + 0.5 * (local * lin).sum(), row["energy_J"], rtol=1e-10
            )
            np.testing.assert_allclose(
                -force[m.fixed[len(g.bottom) : -3]].sum(), row["force_N"], rtol=1e-10
            )
            np.testing.assert_allclose(
                force[m.fixed[: len(g.bottom)]].sum(), row["force_N"], rtol=2e-6
            )
            assert np.linalg.norm(force[m.free]) / row["force_N"] < 1.01e-8
            energy, all_f, j = mat(local)
            assert 0 < j <= js + 1e-12
            all_force = m.project(all_f)
            full = fields["full"][i]
            full_row = r["steps"]["full"][i]
            e = np.linalg.norm(state - full) / np.linalg.norm(full)
            np.testing.assert_allclose(
                e, r["relative_errors"][method][i]["displacement"]
            )
            audit.append(
                dict(
                    min_J_all_points=j,
                    all_point_energy_error=float(
                        abs(energy / full_row["energy_J"] - 1)
                    ),
                    all_point_projected_residual=float(
                        np.linalg.norm(all_force[m.free]) / row["force_N"]
                    ),
                    same_basis_difference=float(
                        np.linalg.norm(state - fields["ddfem"][i])
                        / np.linalg.norm(fields["ddfem"][i])
                    ),
                )
            )
        if optimized:
            assert r["trace_free_dofs"] == len(m.free) - len(g.ids) * basis[1].shape[1]
            for i, entry in enumerate(audit):
                before = fields["hyper"][i]
                diff = float(
                    np.linalg.norm(before - fields[method][i]) / np.linalg.norm(before)
                )
                entry["vs_previous_displacement"] = diff
                assert diff < 1e-8
                for name in ("force_N", "energy_J"):
                    ratio = abs(
                        r["steps"][method][i][name] / r["steps"]["hyper"][i][name] - 1
                    )
                    entry["vs_previous_" + name] = ratio
                    assert ratio < 1e-8
        summary["tests"][key] = audit
        print(key, audit[-1])
    (dest / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("All checks passed. All-point recovery", delta)


if __name__ == "__main__":
    import sys

    check("--condensed" in sys.argv)
