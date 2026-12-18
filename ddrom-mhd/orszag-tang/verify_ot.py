"""Compare the decomposed operator with a native single-block Athena++ OT run."""
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from athena_ot import AthenaBlock, BUILD, HALO, athena_input
from ddom_ot import OTDDFOMModel


def _read_state(path, nx, ny):
    # "cons" also prints Bcc1/Bcc2. CT needs the separately requested B1/B2.
    with path.open() as stream:
        next(stream)
        columns = next(stream).lstrip("#").split()
    fields = ("dens", "mom1", "mom2", "Etot", "B1", "B2")
    data = np.loadtxt(path, usecols=[columns.index(key) for key in fields])
    return data.T.reshape(6, ny, nx)


def native_run(model, t_end):
    """Get native OT initial and final states plus the exact accepted step sizes."""
    if not np.isfinite(t_end) or t_end <= 0:
        raise ValueError("Require a finite positive end time")
    params = athena_input(model.nx, model.ny, model.lx, model.ly, model.gamma)
    params += f"""<job>
problem_id = OT
<output1>
file_type = tab
variable = cons,b1,b2
data_format = %.17e
dt = {2 * t_end:.17g}
"""
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        inputs = folder / "ot.in"
        inputs.write_text(params)
        run = subprocess.run([BUILD / "athena", "-i", inputs, f"time/tlim={t_end:.17g}"],
                             cwd=folder, text=True, stdout=subprocess.PIPE, check=True)
        # The last cycle line reports the next proposed dt after reaching t_end.
        records = re.findall(r"^cycle=(\d+) time=\S+ dt=(\S+)", run.stdout, re.MULTILINE)
        steps = [float(dt) for _, dt in records[:-1]]
        if (not steps or any(int(c) != i for i, (c, _) in enumerate(records))
                or not np.isclose(sum(steps), t_end, rtol=1e-13, atol=0)):
            raise RuntimeError("Incomplete Athena++ timestep log")
        first, last = sorted(folder.glob("OT.block0.out1.*.tab"))
        return (_read_state(first, model.nx, model.ny),
                _read_state(last, model.nx, model.ny), steps)


def native_rhs(block, q, dt, order):
    """Single global block using Athena++ AddFluxDivergence and CT."""
    padded = np.pad(q, ((0, 0), (HALO, HALO + 1), (HALO, HALO + 1)), mode="wrap")
    return block.evaluate(padded, dt, order, direct=True)


def verify():
    model = OTDDFOMModel(96, 96, nsub_x=3, nsub_y=3)
    initial, final, steps = native_run(model, 0.25)
    reference = AthenaBlock(model.nx, model.ny, model.lx, model.ly, model.gamma)
    print(f"96 x 96 OT, 3 x 3 tiles, {len(steps)} native VL2 steps to t=0.25")
    _, _, sy, sx = model.shape
    j, i = np.indices((model.ny, model.nx))
    seam = (i % sx < HALO) | (i % sx >= sx - HALO) | (j % sy < HALO) | (j % sy >= sy - HALO)
    for name, q, dt in (("initial", initial, steps[0]), ("evolved", final, steps[-1])):
        for order in (1, 2):
            dd = model.rhs(model.from_fom_state(q), dt, order)
            expected = native_rhs(reference, q, dt, order)
            actual = model.to_fom_state(dd)
            diff = actual - expected
            rel = np.linalg.norm(diff) / np.linalg.norm(expected)
            imbalance = abs(actual.sum(axis=(1, 2))) / abs(actual).sum(axis=(1, 2))
            print(f"{name} order {order}   relative L2 {rel:.3e}   "
                  f"seam max {abs(diff[:, seam]).max():.3e}   "
                  f"max normalized sum {imbalance.max():.3e}")
            np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)
            np.testing.assert_array_less(imbalance, 1e-13)
            np.testing.assert_allclose(model.div_b(dd), 0, atol=1e-10)

    # Advance independently, taking only the step sizes from the executable.
    state = model.from_fom_state(initial)
    for dt in steps[:-1]:
        state = model.step(state, dt)
    # The implicit operator is checked at a nonzero defect. The reference
    # trajectory itself used VL2, so it need not solve backward Euler.
    target = model.from_fom_state(final)
    be = model.to_fom_state(model.backward_euler_residual(target, state, steps[-1]))
    expected_be = final - model.to_fom_state(state) - steps[-1] * native_rhs(
        reference, final, steps[-1], 2)
    print(f"backward Euler   max residual difference {abs(be - expected_be).max():.3e}")
    np.testing.assert_allclose(be, expected_be, rtol=0, atol=2e-14)

    advanced = model.step(state, steps[-1])
    diff = model.to_fom_state(advanced) - final
    rel = np.linalg.norm(diff) / np.linalg.norm(final)
    div = abs(model.div_b(advanced)).max()
    print(f"final state      relative L2 {rel:.3e}   "
          f"max absolute {abs(diff).max():.3e}   max |div B| {div:.3e}")
    np.testing.assert_allclose(diff, 0, atol=2e-12)
    np.testing.assert_allclose(div, 0, atol=2e-11)


if __name__ == "__main__":
    verify()
