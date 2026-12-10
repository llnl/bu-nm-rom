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
