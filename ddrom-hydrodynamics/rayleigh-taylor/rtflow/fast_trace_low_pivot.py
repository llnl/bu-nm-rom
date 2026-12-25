"""Low-pivot symmetric SuperLU for reduced Rayleigh–Taylor trace systems."""

from hashlib import file_digest
from pathlib import Path

from scipy.sparse.linalg import splu

from .fast_trace import ORDERING, trace_factor_metadata as base_metadata


DIAGONAL_PIVOT_THRESHOLD = 1e-4


def factor_trace_low_pivot(matrix):
    """Factor the original trace matrix with a smaller pivot threshold."""
    return splu(matrix, permc_spec=ORDERING, diag_pivot_thresh=DIAGONAL_PIVOT_THRESHOLD,
                options={"SymmetricMode": True})


def trace_factor_metadata():
    """Report the exact low-pivot settings separately from the default variant."""
    base = base_metadata()
    with Path(__file__).open("rb") as source:
        source_sha256 = file_digest(source, "sha256").hexdigest()
    return {**base, "kernel": "superlu-symmetric-ordering-low-pivot",
            "diag_pivot_thresh": DIAGONAL_PIVOT_THRESHOLD,
            "source_sha256": source_sha256, "base_source_sha256": base["source_sha256"]}
