"""Independent nodal integration, KKT checks, and physical-domain errors."""

import json
import numpy as np
from accelerated import sampled, Monolithic
from check_continuum import Domain
from continuum import ROOT, trial, STEPS
from fast_continuum import OUT, Model, Factor


def verify(n):
    run = json.loads((OUT / f"benchmark{n}.json").read_text())
    domain = Domain(*run["shape"])
    g = domain.b
    nz = g.shape[-1]
    rules = np.load(OUT / "eqp.npz")
    wp, ws = rules[run["plate"]], rules[run["strut"]]
    m = Model(g, wp, ws)
    b, T, drive = trial(g, "pod")
    assert T.shape[1] == m.n
    a = sampled(g, ws)
    a.w[: g.nplate] *= np.tile(wp, nz - 1).reshape(-1, 8)
    zeros = np.zeros(g.nd)
    linear = g.eval(zeros)[2] - a.eval(zeros)[2]
    data = dict(np.load(OUT / f"solution{n}.npz"))
    ref = dict(np.load(ROOT / f"fem{nz}.npz"))
    rng = np.random.default_rng(213)

    def rel(x, y):
        norm = np.linalg.norm(y)
        return float(np.linalg.norm(x - y) / norm) if norm > 1e-7 else None

    def local(v):
        a = v[domain.ids[0]]
        return a[domain.strut] - a[domain.lower].mean(axis=1)[:, None]

    checks = []
    errors = []
    corrections = []
    for i, t in enumerate(STEPS):
        q, u, l = (data[k][i] for k in ("q", "u", "l"))
        row = run["steps"]["optimized"][i]
        np.testing.assert_allclose(T @ q + t * drive, u, atol=1e-10)
        W, f, _, _, _ = a.eval(u, False)
        _, _, _, J, _ = g.eval(u, False)
        assert J > 0
        delta = linear @ u
        W += 0.5 * u @ delta
        f += delta
        np.testing.assert_allclose(W, row["energy"], atol=2e-8, rtol=1e-9)
        net = f - g.C.T @ l
        top = -(b.reactions.T @ net)[3 * g.top + 2].sum()
        np.testing.assert_allclose(top, row["reaction"], atol=1e-8, rtol=1e-9)
        residual = np.linalg.norm(T.T @ net) / max(1, abs(top))
        assert residual < 4e-9, (i, residual)
        full = domain.expand(u)
        target = domain.expand(ref["u"][i])
        gap = domain.offset + full[domain.pairs[:, 1], 0] - full[domain.pairs[:, 0], 0]
        assert (
            gap.min() > -1e-9
            and l.min() >= -1e-8
            and np.max(abs(gap * np.tile(l, domain.count))) < 1e-8
        )
        np.testing.assert_array_equal(l > 1e-8, ref["l"][i] > 1e-8)
        checks.append(
            dict(
                residual=float(residual),
                min_J=J,
                min_gap_mm=float(gap.min()),
                top_N=float(top * domain.count),
                active=int((l > 1e-8).sum() * domain.count),
            )
        )
        errors.append(
            dict(
                global_u=rel(full, target) if t else None,
                local_u=rel(local(full), local(target)) if t else None,
                plate_u=rel(full[domain.plate], target[domain.plate]) if t else None,
                reaction=rel(top, run["steps"]["fem"][i]["reaction"]) if t else None,
                multiplier=rel(l, ref["l"][i]),
                contact_N=rel(l.sum(), ref["l"][i].sum()),
            )
        )
        if i in (0, 8, 12, 16, 24):
            for perturb in (False, True):
                x = q.copy()
                if perturb:
                    x += rng.normal(scale=1e-5, size=len(x))
                y = T @ x + t * drive
                W1, F1, K1, _, _ = a.eval(y)
                E, r, K, _, _ = m.eval(x, -t * g.height, True)
                np.testing.assert_allclose(E, W1 + 0.5 * y @ (linear @ y), atol=2e-8)
                np.testing.assert_allclose(r, T.T @ (F1 + linear @ y), atol=1e-8)
                A = (T.T @ ((K1 + linear) @ T)).tocsc()
                D = (g.C[l > 1e-8] @ T).tocsr()
                np.testing.assert_allclose(
                    D.toarray(), m.C[l > 1e-8].toarray(), atol=1e-10
                )
                rhs = rng.normal(size=len(q))
                gaps = rng.normal(size=D.shape[0])
                z = np.concatenate(Monolithic(A, D).solve(rhs, gaps))
                zz = np.concatenate(Factor(m, K, D.toarray()).solve(rhs, gaps))
                change = rel(zz, z)
                assert change < 1e-7, (i, change)
                corrections.append(dict(index=i, perturb=perturb, relative=change))
    report = dict(checks=checks, errors=errors, corrections=corrections)
    (OUT / f"audit{n}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        n,
        errors[16],
        max(c["residual"] for c in checks),
        max(c["relative"] for c in corrections),
    )


if __name__ == "__main__":
    for n in [64, 1000]:
        verify(n)
