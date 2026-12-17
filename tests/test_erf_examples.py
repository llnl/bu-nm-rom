"""Run the ERF reference and native comparisons from their public example directories."""
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ERF = Path(__file__).resolve().parents[1] / "ddrom-erf"


@pytest.mark.regression
@pytest.mark.parametrize("script", ["check.py", "check_native.py"])
def test_tracer_and_vortex(script):
    subprocess.run([sys.executable, script], cwd=ERF, check=True, timeout=180)


@pytest.mark.regression
def test_density_current_native_step(tmp_path):
    # Keep the two local training trajectories and the independent reference in scratch.
    case = tmp_path / "density_current"
    case.mkdir()
    for name in ("density.py", "prepare.py", "single.py", "single.cpp"):
        shutil.copy(ERF / "density_current" / name, case)
    for name in ("erf_native.py", "blas.hpp"):
        shutil.copy(ERF / name, tmp_path)
    subprocess.run(
        [sys.executable, "-c", """
import numpy as np
from prepare import prepare

prepare(training_end=20, reference_end=10)
from single import run

fields, _, samples = run(end=10)
reference = np.load("full.npy")
assert fields.shape == reference.shape == (3, 128, 512)
relative_error = np.linalg.norm(fields - reference, axis=(1, 2)) / np.linalg.norm(reference, axis=(1, 2))
assert max(relative_error) < 1e-3
assert np.linalg.norm(fields[-1] - fields[0]) > 0
assert np.any(samples[0] > samples[1])
"""],
        cwd=case, check=True, timeout=120,
    )
