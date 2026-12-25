"""Low-fill SuperLU factorization of the symmetric DD-FEM trace system."""

from hashlib import file_digest
from pathlib import Path

import scipy
from scipy.sparse.linalg import splu


ORDERING = "MMD_AT_PLUS_A"
DIAGONAL_PIVOT_THRESHOLD = .01


def factor_trace(matrix):
    """Factor the original sparse trace system using its symmetric pattern."""
    return splu(matrix, permc_spec=ORDERING, diag_pivot_thresh=DIAGONAL_PIVOT_THRESHOLD,
                options={"SymmetricMode": True})


def trace_factor_metadata():
    """Record ordering and pivot settings used for this timing variant."""
    with Path(__file__).open("rb") as source:
        source_sha256 = file_digest(source, "sha256").hexdigest()
    return {"kernel": "superlu-symmetric-ordering", "scipy_version": scipy.__version__,
            "permc_spec": ORDERING, "diag_pivot_thresh": DIAGONAL_PIVOT_THRESHOLD,
            "options": {"SymmetricMode": True}, "source_sha256": source_sha256}
