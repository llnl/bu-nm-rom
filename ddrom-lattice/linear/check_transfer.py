"""Independent checks of the tiled mesh, shared traces and reduced solution."""

import numpy as np
from compression import solve
from ddfem import Cell, Geometry, System, train, metrics

c = Cell()
v, s = train(c)
np.testing.assert_allclose(v.T @ v, np.eye(27), atol=1e-12)
r = 6 + 1 + np.searchsorted(np.cumsum(s * s) / np.dot(s, s), 0.99)
assert r == 10
g = Geometry(2, c)
xyz, _, u, force, energy = solve()
np.testing.assert_allclose(g.xyz, xyz, atol=1e-15)
f = System(g, c)
ref = f.solve("uniform")
np.testing.assert_allclose(ref, u.ravel(), atol=1e-14)
vals = metrics(g, c, ref, ref)
np.testing.assert_allclose(
    [vals["force_N"], vals["strain_energy_J"]], [force, energy], rtol=1e-10
)
# The two neighboring cells agree on global IDs and on the orientation
# of every face degree of freedom, including signs of all vector components.
for axis in range(3):
    p = g.pos[:, axis] == 0
    np.testing.assert_array_equal(
        g.ids[p][:, c.faces[2 * axis + 1]], g.ids[~p][:, c.faces[2 * axis]]
    )
for rank in (r, 27):
    model = System(g, c, c.operators(v[:, :rank]))
    for case in ("uniform", "eccentric"):
        a = model.solve(case)
        reference = f.solve(case)
        np.testing.assert_allclose(a[g.fixed], reference[g.fixed], atol=1e-14)
        err = metrics(g, c, reference, a)
        assert err["energy_norm"] < (0.011 if rank == r else 1e-9)
        # With prescribed displacement and no body loads, the squared
        # energy norm error equals the relative strain energy excess.
        e0 = metrics(g, c, reference, reference)["strain_energy_J"]
        np.testing.assert_allclose(
            err["strain_energy_J"] / e0 - 1, err["energy_norm"] ** 2, atol=1e-11
        )
        faces = a[g.ids[:, c.faces]]
        mask = ~np.isin(g.centers[g.ports, 2], [0, 4])
        np.testing.assert_allclose(
            faces[mask] @ v[:, :rank] @ v[:, :rank].T, faces[mask], atol=1e-14
        )
        if rank == 27:
            np.testing.assert_allclose(a, reference, atol=1e-14)
print(
    "Mesh, reference, rigid motion/POD orthogonality, trace, energy and full-rank checks passed."
)
