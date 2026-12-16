"""Run the standalone numerical checks with fresh trajectories and isolated imports."""

import importlib
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

BIOLOGY = Path(__file__).resolve().parents[1] / "ddrom-biology"
pytestmark = pytest.mark.regression


@pytest.fixture
def load_example(tmp_path, monkeypatch):
    # The standalone scripts share module names and write into their working directory.
    monkeypatch.chdir(tmp_path)
    names = set()
    saved = {}

    def load(name):
        folder = BIOLOGY / name
        monkeypatch.syspath_prepend(str(folder))
        for source in folder.glob("*.py"):
            names.add(source.stem)
            if source.stem in sys.modules:
                saved[source.stem] = sys.modules.pop(source.stem)
        return folder

    yield load
    for name in names:
        sys.modules.pop(name, None)
    sys.modules.update(saved)


@pytest.mark.parametrize("name", ["cardiac-sheet", "plant-tissue"])
def test_sheet_check(load_example, name):
    load_example(name)
    importlib.import_module("check").check()


@pytest.mark.parametrize("name", ["plant-tissue", "lobed-leaf"])
def test_pressure_gradient_requires_two_rows(load_example, name):
    load_example(name)
    from tissue import run

    with pytest.raises(ValueError, match="at least two rows"):
        run(1, 5, 24, 1)


def test_rod_projection_transfer_and_refinement(load_example):
    folder = load_example("elastic-rod")
    from benchmark import FORCE, MOMENT
    from check import check
    from rod import Rod, reference, run

    rest = reference(4)
    with np.load(folder / "contact/frozen.npz") as fit:
        basis, ids, weights = (fit[k] for k in ("basis", "ids", "weights"))
    full, *_ = run(Rod(rest), FORCE, MOMENT, 4)
    sampled, *_ = run(Rod(rest, basis, (ids, weights)), FORCE, MOMENT, 4)
    np.savez(
        "rod_fields.npz", rest=rest, full=full, sampled=sampled,
        basis=basis, ids=ids, weights=weights,
    )
    check()


def test_leaf_packed_equilibria(load_example):
    folder = load_example("lobed-leaf")
    from check_packed import check_trajectory
    from continuation import solve
    from packed import Packed
    from tissue import Model

    with np.load(folder / "rotation_basis.npz") as fit:
        model = Model(3, fit["T"], 6)
    with np.load(folder / "density_rules.npz") as rules:
        weights = rules["adaptive"]
        w = weights[np.linspace(0, len(weights) - 1, model.nc, dtype=int)]
    pressure = np.linspace(0.01, 0.035, model.nc)
    fields, _ = solve(model, Packed(model, w), pressure)
    assert len(check_trajectory(model, w, pressure, fields)) == 6


@pytest.fixture
def supercoil(load_example):
    folder = load_example("elastic-rod/supercoil/multi")
    for name in ("frozen.npz", "start.npz"):
        shutil.copyfile(folder / name, name)


@pytest.mark.parametrize("key", ["full", "sampled"])
def test_supercoil_newton_updates(supercoil, key):
    from check_updates import check
    from run import run

    run(key)
    check(key)


def test_compiled_newton_matches_adaptive(supercoil):
    from adaptive import run
    from native import library

    if not hasattr(library(), "newton"):
        pytest.skip("Optional BLAS/LAPACK Newton loop unavailable")
    standard = run(save=False, fast=False)
    compiled = run(save=False, fast=True)
    assert compiled["accelerated"]
    for field in ("pairs", "iterations", "low"):
        np.testing.assert_array_equal(compiled[field], standard[field])
    np.testing.assert_allclose(compiled["x"], standard["x"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(compiled["reaction"], standard["reaction"], rtol=0, atol=1e-7)
