"""Independent element and compression checks. Run with python linear/check.py."""

import numpy as np
from compression import solve, stiffness

h, young, nu = 0.01, 1e9, 0.3
k = stiffness(h, young, nu)
x = np.indices((2, 2, 2)).reshape(3, -1).T * h
modes = np.linalg.eigvalsh(k)
assert np.count_nonzero(abs(modes) < 1e-10 * modes[-1]) == 6
assert modes[6] > 0
# Uniform axial stress with free Poisson contraction gives energy E eps² V / 2.
u = (x * np.array([nu, nu, -1]) * 0.001).ravel()
np.testing.assert_allclose(u @ k @ u, young * 0.001**2 * h**3, rtol=1e-12)
_, _, u1, f1, e1 = solve()
_, _, u2, f2, e2 = solve(strain=0.002)
np.testing.assert_allclose(u2, 2 * u1, atol=1e-14)
np.testing.assert_allclose([f2, e2], [2 * f1, 4 * e1], rtol=1e-10)
print("Element, equilibrium, energy and load-scaling checks passed.")
