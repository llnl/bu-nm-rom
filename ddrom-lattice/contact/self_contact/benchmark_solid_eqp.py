"""Matched FEM, earlier POD and condensed direct EQP load cycles."""

import contextlib
import io
import json
from time import perf_counter
import numpy as np
from continuum import Mesh, ROOT, simulate, STEPS
from direct_points import kernels
from fast_continuum import OUT, Model

KEYS = ("fem", "previous", "optimized")
PLATE = "p128_7"
STRUT = "s244_7"


def measure(g, key, wp, ws):
    model = None
    start = perf_counter()
    if key == "optimized":
        model = Model(g, wp, ws)
        u, l, rows, q = zip(*model.cycle())
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            u, l, rows = zip(*simulate(g, "pod" if key == "previous" else False))
        q = None
    data = dict(u=np.array(u), l=np.array(l))
    elapsed = perf_counter() - start
    if q is not None:
        data["q"] = np.array(q)
    return data, rows, elapsed


def benchmark(shape):
    nz = shape[-1]
    n = int(2 * np.prod(shape))
    rules = np.load(OUT / "eqp.npz")
    wp, ws = rules[PLATE], rules[STRUT]
    g = Mesh(1, 1, nz)
    times = {k: [] for k in KEYS}
    fields = {}
    logs = {}
    for order in (KEYS, KEYS[::-1], KEYS[1:] + KEYS[:1]):
        for key in order:
            data, rows, t = measure(g, key, wp, ws)
            print(n, key, t, flush=True)
            times[key].append(t)
            if key in fields:
                for field in ("u", "l"):
                    np.testing.assert_allclose(
                        data[field], fields[key][field], rtol=1e-7, atol=1e-8
                    )
            fields[key] = data
            logs[key] = rows
    np.savez_compressed(OUT / f"solution{n}.npz", **fields["optimized"])
    med = {k: float(np.median(v)) for k, v in times.items()}
    for key, old in (("fem", "fem"), ("previous", "dd")):
        archive = np.load(ROOT / f"{old}{nz}.npz")
        for field in ("u", "l"):
            np.testing.assert_allclose(fields[key][field], archive[field], atol=1e-7)
    for key in ("previous", "optimized"):
        np.testing.assert_array_equal(
            fields[key]["l"] > 1e-8, fields["fem"]["l"] > 1e-8
        )
    results = dict(
        shape=shape,
        plate=PLATE,
        strut=STRUT,
        times=times,
        median=med,
        speedup={k: med[k] / med["optimized"] for k in KEYS[:2]},
        steps=logs,
    )
    (OUT / f"benchmark{n}.json").write_text(json.dumps(results, indent=2) + "\n")
    print(med, results["speedup"], flush=True)


if __name__ == "__main__":
    kernels()
    for shape in [(2, 4, 4), (5, 10, 10)]:
        benchmark(shape)
