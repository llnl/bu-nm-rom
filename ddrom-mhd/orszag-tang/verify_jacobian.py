"""Independent centered-difference checks of the OT backward-Euler linearization."""
import argparse

import numpy as np

from athena_ot import AthenaBlock
from ddom_ot import OTDDFOMModel
from verify_ot import native_rhs, native_run


def verify_columns():
    """Exhaust every DD column, including opposite edges and diagonal neighbors."""
    model = OTDDFOMModel(8, 8, 2, 2, lx=1.25, ly=0.84, gamma=1.4)
    dt, h = 0.002, 2e-6
    # Break vortex symmetries. Coordinate directions include perturbations off
    # the div-free manifold since the residual is defined in the full space.
    trial = np.random.default_rng(995).uniform(-0.3, 0.3, model.shape)
    trial[:, 0] += 1.1
    trial[:, 3] += 1.6
    old = trial + 0.01
    evaluation, cache = model.assemble_residual_phase(trial.ravel(), old.ravel(), t_new=dt, dt=dt)
    jac = model.assemble_jacobian_phase(cache).jacobian
    np.testing.assert_array_equal(evaluation.residual,
                                  model.backward_euler_residual(trial, old, dt).ravel())
    fd = np.empty(jac.shape)
    step = np.zeros_like(trial)
    for col in range(trial.size):
        step.flat[col] = h
        plus = model.backward_euler_residual(trial + step, old, dt)
        minus = model.backward_euler_residual(trial - step, old, dt)
        fd[:, col] = ((plus - minus) / (2 * h)).ravel()
        step.flat[col] = 0
    error = jac.toarray() - fd
    print(f"8 x 8, 2 x 2 tiles, all {trial.size} columns, h={h:g}")
    print(f"relative Frobenius {np.linalg.norm(error)/np.linalg.norm(fd):.3e}   "
          f"max absolute {abs(error).max():.3e}")
    np.testing.assert_allclose(jac.toarray(), fd, rtol=3e-7, atol=3e-9)


def verify_evolved():
    """Compare a DD action with differences of Athena++'s native single-block operator."""
    model = OTDDFOMModel(96, 96, 3, 3)
    initial, evolved, steps = native_run(model, 0.25)
    dt = steps[-1]
    q = model.from_fom_state(evolved)
    v = np.random.default_rng(123).normal(size=model.shape)
    v /= abs(v).max()
    jac = model.backward_euler_jacobian(q, dt)
    action = (jac @ v.ravel()).reshape(model.shape)
    jvp = model.backward_euler_jvp(q, v, dt)
    print(f"96 x 96, 3 x 3 tiles, t=0.25, {q.size} unknowns, {jac.nnz} CSR entries")
    print(f"CSR vs matrix-free Jv max absolute {abs(action-jvp).max():.3e}")
    np.testing.assert_allclose(action, jvp, rtol=2e-12, atol=2e-12)

    reference = AthenaBlock(model.nx, model.ny, model.lx, model.ly, model.gamma)
    direction = model.to_fom_state(v)
    tangent = model.to_fom_state(action)

    def residual(state):
        # Any fixed old state gives the same derivative.
        return state - initial - dt * native_rhs(reference, state, dt, order=2)

    # A wide perturbation can switch the limiter or an HLLD branch. Report
    # the sweep and enforce the tolerance at a fixed, small perturbation.
    for h in (1e-6, 1e-7, 3e-8, 1e-8):
        fd = (residual(evolved + h*direction) - residual(evolved - h*direction)) / (2*h)
        error = tangent - fd
        relative = np.linalg.norm(error) / np.linalg.norm(fd)
        print(f"h={h:g}   relative L2 {relative:.3e}   max absolute {abs(error).max():.3e}")
        if h == 3e-8:
            np.testing.assert_array_less(relative, 2e-8)
            np.testing.assert_allclose(tangent, fd, rtol=2e-7, atol=1e-7)


def verify_large():
    """A 1.57-million-unknown test without constructing the global sparse matrix."""
    model = OTDDFOMModel(512, 512, 4, 4)
    dt, h = 1e-4, 1e-5
    initial, evolved, _ = native_run(model, dt)
    old, q = map(model.from_fom_state, (initial, evolved))
    # Scaling density, momenta and energy by a and face B by sqrt(a)
    # scales the corresponding rates the same way. Differentiate at a=1.
    v = q.copy()
    v[:, 4:] *= 0.5
    jv = model.backward_euler_jvp(q, v, dt)
    expected = q - dt * model.rhs(q, dt)
    expected[:, 4:] *= 0.5
    plus = model.backward_euler_residual(q + h*v, old, dt)
    minus = model.backward_euler_residual(q - h*v, old, dt)
    fd = (plus - minus) / (2*h)
    print(f"512 x 512, 4 x 4 tiles, matrix-free scaling direction, h={h:g}")
    print(f"relative L2 vs centered differences {np.linalg.norm(jv-fd)/np.linalg.norm(fd):.3e}"
          f"   vs scaling law {np.linalg.norm(jv-expected)/np.linalg.norm(expected):.3e}")
    np.testing.assert_allclose(jv, expected, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(jv, fd, rtol=2e-9, atol=2e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--large", action="store_true", help="also run the 512 x 512 check")
    args = parser.parse_args()
    verify_columns()
    verify_evolved()
    if args.large:
        verify_large()
