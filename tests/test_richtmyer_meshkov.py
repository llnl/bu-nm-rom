"""Clean-checkout checks for the native RMI example and its README animation."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import pytest


EXAMPLE = (
    Path(__file__).resolve().parents[1] / "ddrom-hydrodynamics/richtmyer-meshkov"
)


@pytest.mark.regression
def test_rmi_normal_launch_compiles_and_runs_native_solvers():
    result = subprocess.run(
        [sys.executable, "-B", "benchmark.py", "smoke"],
        cwd=EXAMPLE, capture_output=True, text=True, check=True,
    )
    evidence = json.loads(result.stdout)
    assert evidence["dg_steps"] > 1
    for name in ("pod", "autoencoder"):
        replay = evidence["reduced"][name]
        assert replay["native_symbol"] == "solve_sampled"
        assert replay["steps"] > 1
        assert replay["relative_difference"] < 0.01


def test_rmi_readme_animation_decodes_all_frames():
    subprocess.run(
        [sys.executable, "-B", "media/render.py", "--verify", "media"],
        cwd=EXAMPLE, check=True,
    )


def test_rmi_fourth_case_replay_validates_its_runtime_package():
    result = subprocess.run(
        [sys.executable, "-I", "-B", "campaign4.py", "verify"],
        cwd=EXAMPLE, capture_output=True, text=True, check=True,
    )
    assert "104 reduced cases, ten coarse grids and fine DG" in result.stdout
    assert "harmonic32-r68-autoencoder" in result.stdout


@pytest.mark.regression
def test_rmi_moving_shear_runner_produces_both_periods(tmp_path):
    with TemporaryDirectory(dir=tmp_path) as scratch:
        output = Path(scratch) / "replay"
        subprocess.run(
            [
                sys.executable, "-I", "-B", "vorticity.py", "stream32-r68-pod",
                "--output", str(output),
            ],
            cwd=EXAMPLE, check=True,
        )
        report = json.loads((output / "summary.json").read_text())
        assert report["checks_passed"]
        assert report["saved_frames"] == 105
        assert report["translated_periods"] == 2
        assert report["step_count"] > report["saved_frames"]
        assert report["step_sha256"]
        assert report["min_pressure"] > 0
        assert (output / "trajectory.npz").stat().st_size > 309_657_600
