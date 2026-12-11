"""Build the full domains, merge shared nodes, and check all equilibrium states."""

import json
import ctypes as ct
import numpy as np
from scipy import sparse as sp
from scipy.sparse.csgraph import connected_components
from solid import kernel, MU, LAM
from continuum import Mesh, trial, ROOT, STEPS


class Domain:
    def __init__(self, nx, ny, nz):
        b = self.b = Mesh(1, 1, nz)
        self.shape = nx, ny, nz
        self.count = nx * ny
        i, j = np.indices((nx, ny)).reshape(2, -1)
        self.sign = np.column_stack((1 - 2 * (i % 2), 1 - 2 * (j % 2), np.ones(len(i))))
        origin = np.column_stack((9 * i, 3 * j + j % 2, 0 * i))
        xyz = b.x * self.sign[:, None] + origin[:, None]
        self.x, inverse = np.unique(
            xyz.reshape(-1, 3).round(10), axis=0, return_inverse=True
        )
        self.ids = ids = inverse.reshape(self.count, -1).astype(np.int32)
        self.mult = np.bincount(ids.ravel())
        self.cellids = np.ascontiguousarray(ids[:, b.e], dtype=np.int32)
        # Permute reflected brick nodes for a right-handed exported mesh.
        self.e = np.vstack(
            [
                cells[:, np.arange(8) ^ int((s[0] < 0) * 4 + (s[1] < 0) * 2)]
                for cells, s in zip(self.cellids, self.sign)
            ]
        )
        self.pairs = np.vstack(
            [a[b.pairs][:, :: int(s[0])] for a, s in zip(ids, self.sign)]
        )
        self.plate = np.unique(ids[:, b.plate])
        self.top = np.flatnonzero(self.x[:, 2] == b.height)
        self.bot = np.flatnonzero(self.x[:, 2] == 0)
        self.free = np.ones(self.x.shape, bool)
        self.free[np.r_[self.top, self.bot]] = False
        self.free[np.isin(self.x[:, 0], [-4.5, 9 * nx - 4.5]), 0] = False
        self.free[np.isin(self.x[:, 1], [-1, 3 * ny - 1]), 1] = False
        # Face connectivity excludes detached components and edge-only joins.
        faces = np.vstack(
            [
                self.e[:, np.arange(8) & mask == side]
                for mask in (1, 2, 4)
                for side in (0, mask)
            ]
        )
        _, match, cnt = np.unique(
            np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
        )
        assert cnt.max() == 2
        match = match.ravel()
        shared = np.where(cnt[match] == 2)[0]
        links = (shared[np.argsort(match[shared])] % len(self.e)).reshape(-1, 2)
        graph = sp.coo_matrix((np.ones(len(links)), links.T), shape=(len(self.e),) * 2)
        assert connected_components(graph, directed=False, return_labels=False) == 1
        self.nfaces = len(links)
        assert len(self.plate) == (18 * nx + 1) * (6 * ny + 1) * 3 * (nz - 1)
        self.offset = self.x[self.pairs[:, 1], 0] - self.x[self.pairs[:, 0], 0]
        self.wrk = np.empty(len(b.e))
        self.fn = kernel()
        self.grad = [np.ascontiguousarray(b.G * s) for s in self.sign]
        self.gather = np.unique(ids, return_index=True)[1]
        self.strut = np.array([idx for idx, _ in b.parts])
        self.lower = self.strut[:, np.arange(0, 225, 25)]

    def expand(self, u):
        v = u.reshape(-1, 3) * self.sign[:, None]
        disp = v.reshape(-1, 3)[self.gather]
        assert np.max(abs(disp[self.ids] - v)) < 1e-9
        return disp

    def audit(self, u, l, body, T, rom):
        v = self.expand(u)
        mult = np.tile(l, self.count)
        gap = self.offset + v[self.pairs[:, 1], 0] - v[self.pairs[:, 0], 0]
        assert (
            gap.min() > -1.1e-9
            and mult.min() >= -1e-8
            and np.max(abs(gap * mult)) < 1e-8
        )
        f = np.zeros_like(v)
        energy = 0.0
        J = np.inf
        for cells, G in zip(self.cellids, self.grad):
            jj = ct.c_double()
            energy += self.fn(
                len(cells),
                cells.ctypes.data,
                G.ctypes.data,
                body.w.ctypes.data,
                v.ctypes.data,
                MU,
                LAM,
                f.ctypes.data,
                None,
                self.wrk.ctypes.data,
                ct.byref(jj),
            )
            J = min(J, jj.value)
        assert np.isfinite(energy) and J > 0
        np.add.at(f[:, 0], self.pairs[:, 0], mult)
        np.add.at(f[:, 0], self.pairs[:, 1], -mult)
        if rom:
            # Pull back assembled global forces through the shared-node averaging map.
            local = (f / self.mult[:, None])[self.ids] * self.sign[:, None]
            local = local.reshape(self.count, -1)
            residual = (T.T @ local.T).T
            top = -float((body.reactions.T @ local.sum(axis=0))[3 * body.top + 2].sum())
        else:
            residual = f[self.free]
            top = -float(f[self.top, 2].sum())
        return dict(
            j_min=float(J),
            max_free_residual=float(abs(residual).max()),
            top_N=top,
            contact_N=float(mult.sum()),
            active=int((mult > 1e-8).sum()),
            min_gap_mm=float(gap.min()),
            energy_Nmm=energy,
        )


def verify(nx, ny, nz):
    n = 2 * nx * ny * nz
    mesh = Domain(nx, ny, nz)
    print("domain", n, len(mesh.x), len(mesh.e), flush=True)
    b = mesh.b
    np.savez_compressed(
        ROOT / f"mesh{n}.npz",
        x=mesh.x,
        e=mesh.e,
        pairs=mesh.pairs,
        ids=mesh.ids,
        sign=mesh.sign,
        plate=mesh.plate,
    )
    results = {}
    fields = {}
    for key in ("fem", "dd"):
        name = key + str(nz)
        body, T, _ = trial(b, "pod" if key == "dd" else False)
        data = fields[key] = dict(np.load(ROOT / (name + ".npz")))
        rows = json.loads((ROOT / (name + ".json")).read_text())["rows"]
        assert len(rows) == len(data["u"]) == len(STEPS)
        records = []
        for i, (u, l, row) in enumerate(zip(data["u"], data["l"], rows)):
            rec = mesh.audit(u, l, body, T, key == "dd")
            assert abs(rec["top_N"] - row["reaction"] * mesh.count) < 1e-6
            assert rec["max_free_residual"] < 1e-6
            assert rec["active"] == row["active"] * mesh.count
            records.append(rec)
        results[key] = records
        print(key, records[16], flush=True)

    def rel(a, b):
        return (
            float(np.linalg.norm(a - b) / np.linalg.norm(b))
            if np.linalg.norm(b) > 1e-6
            else None
        )

    stats = []
    for i, t in enumerate(STEPS):
        a, c = [mesh.expand(fields[k]["u"][i]) for k in ("dd", "fem")]

        def local(v):
            tile = v[mesh.ids[0]]
            return tile[mesh.strut] - tile[mesh.lower].mean(axis=1)[:, None]

        l, r = [fields[k]["l"][i] for k in ("dd", "fem")]
        m = mesh.plate
        stats.append(
            dict(
                strain=float(t),
                global_u=rel(a, c),
                local_u=rel(local(a), local(c)),
                plate_u=rel(a[m], c[m]),
                multiplier=rel(l, r),
                mismatches=int(((l > 1e-8) != (r > 1e-8)).sum() * mesh.count),
                reaction=(
                    rel(results["dd"][i]["top_N"], results["fem"][i]["top_N"])
                    if t
                    else None
                ),
            )
        )
    print("peak", stats[16], flush=True)
    report = dict(
        shape=mesh.shape,
        nodes=len(mesh.x),
        bricks=len(mesh.e),
        plate_bricks=mesh.count * b.nplate,
        shared_faces=mesh.nfaces,
        free_dofs=int(mesh.free.sum()),
        contacts=len(mesh.pairs),
        errors=stats,
        checks=results,
    )
    (ROOT / f"audit{n}.json").write_text(json.dumps(report, indent=2) + "\n")


def check_independent():
    """Compare the mirror construction with a full-width 64-strut nonlinear solve."""
    g = Mesh(2, 4, 4)
    domain = Domain(2, 4, 4)
    ref = np.load(ROOT / "complete64.npz")
    unit = np.load(ROOT / "fem4.npz")
    lookup = {tuple(x.round(10)): i for i, x in enumerate(g.x)}
    perm = np.array([lookup[tuple(x)] for x in domain.x])
    pair_index = {tuple(pair): i for i, pair in enumerate(g.pairs)}
    pl = np.array([pair_index[tuple(pair)] for pair in perm[domain.pairs]])
    checks = []
    for a, b, r, s in zip(unit["u"], unit["l"], ref["u"], ref["l"], strict=True):
        u = domain.expand(a)
        l = np.tile(b, domain.count)
        checks.append(
            dict(
                field_mm=float(abs(u - r.reshape(-1, 3)[perm]).max()),
                lambda_N=float(abs(l - s[pl]).max()),
            )
        )
    print(
        "Independent full-width validation",
        max(c["field_mm"] for c in checks),
        max(c["lambda_N"] for c in checks),
    )
    assert len(checks) == 33 and all(max(c.values()) < 1e-6 for c in checks)
    (ROOT / "independent64.json").write_text(json.dumps(checks, indent=2) + "\n")


if __name__ == "__main__":
    verify(2, 4, 4)
    verify(5, 10, 10)
    if (ROOT / "complete64.npz").exists():
        check_independent()
