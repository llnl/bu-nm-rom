"""Exercise the standalone lattice scripts without changing repository imports."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.regression
@pytest.mark.parametrize("script", ["check.py", "check_transfer.py"])
def test_lattice(script):
    folder = Path(__file__).resolve().parents[1] / "ddrom-lattice" / "linear"
    subprocess.run([sys.executable, str(folder / script)], check=True, timeout=120)


@pytest.mark.regression
def test_nonlinear_matched(tmp_path):
    """Run both loads from the frozen rule without saved displacement fields."""
    import shutil

    source = Path(__file__).resolve().parents[1] / "ddrom-lattice"
    case = tmp_path / "ddrom-lattice"
    shutil.copytree(source, case, ignore=shutil.ignore_patterns("fields_*.npz", "__pycache__"))
    for args in (
        ["run_matched.py", "--cells", "3", "--repeats", "1"],
        ["check_matched.py"],
    ):
        subprocess.run(
            [sys.executable, *args], cwd=case / "nonlinear", check=True, timeout=180
        )


@pytest.mark.regression
def test_woodpile_projection():
    # The 2 x 2 check creates a fresh displacement and compares the projected
    # material force and tangent to direct nodal assembly with the frozen basis.
    folder = Path(__file__).resolve().parents[1] / "ddrom-lattice/contact/woodpile"
    subprocess.run([sys.executable, "check.py"], cwd=folder, check=True, timeout=180)


@pytest.mark.regression
def test_dane_measurements():
    folder = Path(__file__).resolve().parents[1] / "ddrom-lattice/contact/woodpile"
    subprocess.run([sys.executable, "check_dane.py"], cwd=folder, check=True, timeout=30)


@pytest.mark.regression
def test_woodpile_threaded_assembly():
    if int(os.getenv("SLURM_CPUS_PER_TASK", "2")) < 2 or (
        hasattr(os, "sched_getaffinity") and len(os.sched_getaffinity(0)) < 2
    ):
        pytest.skip("Requires two CPUs")
    folder = Path(__file__).resolve().parents[1] / "ddrom-lattice/contact/woodpile"
    subprocess.run(
        [sys.executable, "-c", """
import numpy as np
from finite import mesh, Solid
from parallel_woodpile import configure_body

x, e, *_ = mesh(1)
body = Solid(x, e)
u = np.random.default_rng(173).normal(0., 2e-5, body.nd)
energy, force, K, jacobian, parts = body.eval(u)
configure_body(body)
W, f, tangent, J, local = body.eval(u)
np.testing.assert_allclose([W, J], [energy, jacobian], rtol=1e-12)
np.testing.assert_allclose(f, force, rtol=1e-12, atol=1e-13)
np.testing.assert_array_equal(local, parts)
np.testing.assert_array_equal(tangent.data, K.data)
np.testing.assert_allclose(body.eval(u, False)[1], force, rtol=1e-12, atol=1e-13)
"""],
        cwd=folder, env=dict(os.environ, WOODPILE_THREADS="2"), check=True, timeout=60,
    )


@pytest.mark.regression
def test_solid_plate_contact_cycle():
    folder = Path(__file__).resolve().parents[1] / "ddrom-lattice/contact/self_contact"
    subprocess.run(
        [sys.executable, "-c", """
import numpy as np
from benchmark_solid_eqp import PLATE, STRUT
from continuum import Mesh, simulate, STEPS
from fast_continuum import Model, OUT

mesh = Mesh(1, 1, 4)
with np.load(OUT / "eqp.npz") as rules:
    reduced = Model(mesh, rules[PLATE], rules[STRUT])
had_contact = False
for (u, multipliers, row, _), (u_full, exact, _) in zip(reduced.cycle(), simulate(mesh, False), strict=True):
    np.testing.assert_array_equal(multipliers > 1e-8, exact > 1e-8)
    assert np.linalg.norm(u - u_full) <= 0.002 * np.linalg.norm(u_full) + 1e-10
    had_contact |= np.any(exact > 1e-8)
assert had_contact and row["strain"] == STEPS[-1] and not np.any(exact > 1e-8)
"""],
        cwd=folder, check=True, timeout=180,
    )
