"""Native Athena++ baselines and conservative transfer to the fine reporting mesh."""
from pathlib import Path
import re
import subprocess
import tempfile
from time import process_time

import numpy as np

from vortex_native import NativeCase, SAVE_DT, input_file


def _refine_corners(a, factor, axis):
    """Interpolatory periodic cubic on corner values (Catmull–Rom)."""
    x = np.moveaxis(a, axis, -1)
    out = np.empty((*x.shape[:-1], x.shape[-1]*factor))
    m, p, pp = (np.roll(x, shift, axis=-1) for shift in (1, -1, -2))
    for i in range(factor):
        t = i/factor
        out[..., i::factor] = x + 0.5*t*((p-m) + t*((2*m-5*x+4*p-pp)
                                                    + t*(3*(x-p)+pp-m)))
    return np.moveaxis(out, -1, axis)


def prolong(q, factor):
    """Preserve cell averages, mean face fluxes and CT on a square periodic mesh."""
    q = np.asarray(q, dtype=float)
    if (not isinstance(factor, int) or factor < 1 or q.ndim != 3
            or q.shape[0] != 6 or q.shape[1] != q.shape[2]):
        raise ValueError("Expected six square fields and a positive integer refinement")
    if factor == 1:
        return q.copy()
    n = q.shape[-1]
    size = n*factor
    fine = np.empty((6, size, size))
    u = q[:4]
    t = (np.arange(factor)+0.5)/factor - 0.5
    dx = 0.5*(np.roll(u, -1, axis=2)-np.roll(u, 1, axis=2))
    dy = 0.5*(np.roll(u, -1, axis=1)-np.roll(u, 1, axis=1))
    fine[:4].reshape(4, n, factor, n, factor)[:] = (
        u[:, :, None, :, None] + dx[:, :, None, :, None]*t
        + dy[:, :, None, :, None]*t[:, None, None])

    # Integrate along one row then up each column. With div B = 0 the potential
    # is path-independent. Keep the two constant fluxes outside the curl.
    bx, by = q[4:]
    mx, my = bx.mean(), by.mean()
    a = np.zeros_like(bx)
    a[0, 1:] = -np.cumsum(by[0, :-1]-my)
    a[1:] = a[0] + np.cumsum(bx[:-1]-mx, axis=0)
    if not (np.allclose(np.roll(a, -1, 0)-a+mx, bx, atol=1e-10, rtol=0)
            and np.allclose(a-np.roll(a, -1, 1)+my, by, atol=1e-10, rtol=0)):
        raise ValueError("Expected divergence-free coarse faces")
    a = _refine_corners(_refine_corners(a, factor, 1), factor, 0)
    fine[4] = factor*(np.roll(a, -1, 0)-a) + mx
    fine[5] = factor*(a-np.roll(a, -1, 1)) + my
    return fine


def native_baseline(binary, target, cells, repeats, forecast_frames=1):
    """Time native evolution without HDF5 and verify its full cycle schedule."""
    if (target.n != 1 or target.cells % cells or repeats < 1
            or not 1 <= forecast_frames < target.frames):
        raise ValueError("Expected single vortex and nested grids")
    with tempfile.TemporaryDirectory() as temp:
        case = NativeCase(Path(temp), 1, target.index, cells=cells, frames=forecast_frames+1)
        case.generate(binary)
        case.check_initial()
        schedule = np.concatenate(case.intervals())
        native = case.model.to_fom_state(case.frame(forecast_frames))
        if cells == target.cells:
            expected = target.model.to_fom_state(target.frame(forecast_frames))
            np.testing.assert_allclose(native, expected, atol=1e-11, rtol=1e-11)
        deck = input_file(1, cells, pair=case.tiles[0, 0], frames=case.frames).split("<output1>")[0]
        (case.folder / "timed.in").write_text(deck)
        solver, transfer = [], []
        for _ in range(repeats):
            result = subprocess.run([binary.resolve(), "-i", "timed.in"], cwd=case.folder,
                                    stdout=subprocess.PIPE, text=True, check=True)
            match = re.search(r"^time=(\S+) cycle=(\d+)", result.stdout, re.M)
            if (not match or abs(float(match[1])-forecast_frames*SAVE_DT) > 1e-12
                    or int(match[2]) != len(schedule)):
                raise RuntimeError("Inconsistent timed native simulation")
            steps = re.findall(r"^cycle=\d+ time=\S+ dt=(\S+)", result.stdout, re.M)
            np.testing.assert_allclose(np.array(steps[:-1], float), schedule, rtol=1e-11, atol=1e-14)
            solver.append(float(re.search(r"cpu time used\s*=\s*(\S+)", result.stdout)[1]))
            if cells == target.cells:
                state = native
                transfer.append(0.)
            else:
                start = process_time()
                state = prolong(native, target.cells//cells)
                transfer.append(process_time()-start)
    return state, len(schedule), solver, transfer
