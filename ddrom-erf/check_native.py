"""Compile the native kernels and check small results without training or videos."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / name) for name in ("tracer", "vortex", "density_current")]


def check_decoder():
    from demo import TracerROM, wide_modes, initial
    from fast_decode import make_decoder

    model = TracerROM(wide_modes(), 12, 64)
    field = initial(64, 2, 4, 4)
    decode, backend = make_decoder(model)
    assert backend != "NumPy", "Native decoder unavailable"
    np.testing.assert_allclose(
        decode(model.advance(model.project(field))),
        model.predict(field),
        rtol=1e-12,
        atol=1e-12,
    )
    print("Tracer decoder passed with", backend)


def check_vortex():
    from hyper import compile_kernel
    from reduced import build
    from adaptive import compile_adaptive
    from mixed import build_mixed
    from verify_scale import build_full, full_solve
    import vortex

    compile_kernel()
    build()
    compile_adaptive(28)
    compile_adaptive(28, local=True)
    build_mixed()
    q = vortex.initial(48, [(12, 12, 1, vortex.BETA)])
    np.testing.assert_allclose(
        full_solve(q, 3, build_full()),
        list(vortex.integrate(q, 3))[-1],
        rtol=1e-11,
        atol=1e-11,
    )
    print("Vortex kernels compiled and the full step matched NumPy.")


if __name__ == "__main__":
    from erf_native import build

    check_decoder()
    check_vortex()
    build(ROOT / "density_current/single.cpp", blas=True).solve_grid_v2
    print(
        "Density-current kernel loaded. Run verify.py after prepare.py for numerical checks."
    )
