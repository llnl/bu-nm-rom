"""Portable smoke tests for the tracer and vortex, without video or compilation."""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / name) for name in ("tracer", "vortex")]


def check_tracer():
    import demo
    from benchmark import original

    field = demo.initial(64, 2, 4, 4)
    gold = demo.read_gold()
    full = demo.integrate(demo.transport(64, 8), field.ravel())
    assert demo.rel(full[-1].reshape(64, 64), gold) < 1e-11
    modes = demo.wide_modes()
    rom = demo.TracerROM(modes, 12).predict(field)
    np.testing.assert_allclose(
        rom, original(modes, 12, 64)(field), atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(rom.sum((1, 2)), field.sum(), rtol=1e-12)
    error = demo.rel(rom[-1], gold)
    assert error < 0.02
    print(f"Tracer passed. Final relative error {error:.3%}.")


def check_vortex():
    import vortex
    from reduction import Model, train
    from run import errors

    q = vortex.initial(48, [(12, 12, 1, vortex.BETA)])
    ref = vortex.gold()
    full = list(vortex.integrate(q, 10))[-1]
    assert max(errors(vortex.output(full), ref).values()) < 1e-11
    rom = np.array(list(vortex.integrate(q, 10, Model(train(8), 80, 48))))
    np.testing.assert_allclose(rom.sum((2, 3)) / q.sum((1, 2)), 1.0, rtol=1e-12)
    error = errors(vortex.output(rom[-1]), ref)["density"]
    assert error < 0.09
    print(f"Vortex passed. Fixed-rank density-deficit error {error:.3%}.")


def check_reduced_grid_limit():
    from reduced import Reduced

    # Reject unsupported grids before allocating arrays or loading Accelerate.
    for n in (512, 1024, 2048):
        with np.testing.assert_raises_regex(ValueError, "48x48 and 256x256"):
            Reduced(None, n, None, None)
    print("Fixed-rank vortex grid validation passed.")


if __name__ == "__main__":
    check_reduced_grid_limit()
    check_tracer()
    check_vortex()
