"""Exercise the standalone lattice scripts without changing repository imports."""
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
