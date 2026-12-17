"""Recompute separation independently on the entire piecewise-linear centerline."""

import json
import hashlib
from pathlib import Path
import numpy as np
from multi import DS, D, start, evaluate
from rod import centerline, fields, strains
from run import TURNS


def dot(u, v):
    return np.einsum("ij,ij->i", u, v)


def distance(x, cut=256, cap=np.inf):
    # A node pair one unit apart supplies a conservative upper bound.
    best = min(cap, np.linalg.norm(x[512:] - x[:-512], axis=1).min()) + 1.0e-12
    size = 64
    i, j = np.triu_indices((len(x) - 1) // size, 1)
    while True:
        blocks = np.lib.stride_tricks.sliding_window_view(x, size + 1, axis=0)[::size]
        low, high = blocks.min(2), blocks.max(2)
        gap = np.maximum(0, np.maximum(low[i] - high[j], low[j] - high[i]))
        keep = (dot(gap, gap) <= best**2) & ((j - i + 1) * size - 1 >= cut)
        i, j = i[keep], j[keep]
        if len(i) == 0:
            return best
        r = x[size * i] - x[size * j]
        valid = (j - i) * size >= cut
        if valid.any():
            best = min(best, np.sqrt(dot(r, r)[valid].min()) + 1.0e-12)
        if size == 1:
            break
        i = (2 * i[:, None] + [0, 1, 0, 1]).ravel()
        j = (2 * j[:, None] + [0, 0, 1, 1]).ravel()
        size //= 2
    u = x[i + 1] - x[i]
    v = x[j + 1] - x[j]
    r = x[i] - x[j]
    uu, vv = dot(u, u), dot(v, v)
    for sign in (0, 1):
        for y, e, ee in ((r + sign * u, v, vv), (-r + sign * v, u, uu)):
            diff = y - (dot(y, e) / ee).clip(0, 1)[:, None] * e
            best = min(best, np.sqrt(dot(diff, diff).min()))
    cross = np.cross(u, v)
    det = dot(cross, cross)
    s = dot(np.cross(-r, v), cross)
    t = dot(np.cross(-r, u), cross)
    ok = (det > 0) & (s > 0) & (s < det) & (t > 0) & (t < det)
    if ok.any():
        best = min(best, np.min(abs(dot(r, cross)[ok]) / np.sqrt(det[ok])))
    return float(best)


def zones(p, f):
    # Project the loaded site pairs onto the first arm in material coordinates.
    ids = np.argsort(p[:, 0])
    groups = np.split(ids, 1 + np.where(np.diff(p[ids, 0]) * DS > 0.065)[0])
    return [
        dict(
            lo=float(p[g, 0].min() * DS),
            hi=float(p[g, 0].max() * DS),
            load=float(f[g].sum()),
            pair=np.average(p[g] * DS, weights=f[g], axis=0).tolist(),
        )
        for g in groups
        if len(g) and f[g].sum() > 1e-6
    ]


def main():
    digest = hashlib.sha256(np.load("frozen.npz")["basis"].tobytes()).hexdigest()
    assert digest == "fc685bdf9b232969b01f65d1c651f77dc699f6668911c9d0a5beb44c37f43dd2"
    stats = dict(basis_sha256=digest)
    if Path("timing.json").exists():
        times = json.loads(Path("timing.json").read_text())
        stats["speedup"] = np.median(times["full"]) / np.median(times["sampled"])
    geom = {}
    for key in ["full", "sampled"]:
        m, h = start(key == "sampled")
        z = np.load(key + ".npz")
        geom[key] = z["x"]
        steps = []
        for a, q, x, t, r in zip(
            TURNS, z["q"], geom[key], z["torque"], z["reaction"], strict=True
        ):
            y = m.recover(q)
            assert np.max(abs(centerline(y) - x)) < 1e-11
            assert (
                abs(q[-1] - 2 * np.pi * a) < 1e-10 and max(abs(q[m.fixed[:-1]])) < 1e-10
            )
            assert np.max(abs(np.linalg.norm(np.diff(x, axis=0), axis=1) - DS)) < 1e-12
            _, p, f, tau, res, _ = evaluate(m, q, False)
            assert res < 1e-9 and abs(tau - t) < 1e-9 and abs(f.sum() - r) < 1e-8
            gap = distance(x) - D
            assert gap >= -1e-9
            twist = DS * strains(fields(y))[:, 2].sum() / (2 * np.pi)
            steps.append(
                dict(
                    turn=a,
                    torque=t,
                    extension=x[-1, 0],
                    reaction=r,
                    clearance=gap,
                    residual=res,
                    material_turns=twist,
                    sites=len(p),
                    zones=zones(p, f),
                )
            )
        stats[key] = dict(steps=steps, substeps=int(z["substeps"]))
        print(
            key,
            "min gap",
            min(s["clearance"] for s in steps),
            "max residual",
            max(s["residual"] for s in steps),
        )
        print(
            "zone transitions",
            [
                (s["turn"], len(s["zones"]))
                for k, s in enumerate(steps)
                if not k or len(s["zones"]) != len(steps[k - 1]["zones"])
            ],
        )
        print(steps[-1])
    ref = np.zeros_like(geom["full"][0])
    ref[:, 0] = np.arange(len(ref)) * DS

    def norm(x):
        return np.linalg.norm(x, axis=(1, 2))

    e = norm(geom["sampled"] - geom["full"]) / norm(geom["full"] - ref)
    stats["error"] = e.tolist()
    print("relative displacement final, max", e[-1], max(e))
    assert max(e) < 0.001
    for key in ("full", "sampled"):
        for step in stats[key]["steps"]:
            assert len(step["zones"]) == (2 if 1.44 <= step["turn"] < 1.70 else 1)
    assert all(
        abs(a["reaction"] - b["reaction"]) < 0.01
        for a, b in zip(stats["full"]["steps"], stats["sampled"]["steps"])
    )
    for name in ["torque", "extension", "reaction"]:
        a, b = [
            np.array([s[name] for s in stats[k]["steps"]]) for k in ("full", "sampled")
        ]
        print(
            name, "max abs, final rel", max(abs(a - b)), abs(a[-1] - b[-1]) / abs(a[-1])
        )
    Path("metrics.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
