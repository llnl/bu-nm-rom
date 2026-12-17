"""Exact local static condensation of contact-inactive interior coordinates."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import os
import sys
import tempfile

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


@lru_cache(None)
def library():
    mkl = os.environ.get("WOODPILE_SOLVER") == "pardiso"
    if mkl:
        root = Path(os.environ["MKLROOT"])
        if os.getenv("MKL_INTERFACE_LAYER", "LP64") != "LP64":
            raise ValueError("PARDISO expects an LP64 oneMKL installation")
        flags = [
            "-I" + str(root / "include"),
            "-L" + str(root / "lib/intel64"),
            "-lmkl_rt",
            "-lpthread",
            "-lm",
            "-ldl",
        ]
    elif sys.platform == "darwin":
        flags = ["-framework", "Accelerate"]
    else:
        return None
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "factor.so"
        code = "schur_mkl.c" if mkl else "schur_factor.c"
        subprocess.run(
            [
                "cc",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name(code)),
                *flags,
                "-o",
                str(path),
            ],
            check=True,
        )
        lib = ct.CDLL(str(path))
    lib.pardiso = mkl

    def checked(status, fn, args):
        if status:
            raise np.linalg.LinAlgError(f"{fn.__name__} PARDISO error {status}")
        return None

    if mkl:
        lib.wp_solve.errcheck = lib.wp_solve_float.errcheck = checked
    p = ct.c_void_p
    lib.wp_factor.restype = p
    lib.wp_factor.argtypes = [ct.c_int, p, p, p]
    lib.wp_solve.restype = ct.c_int if mkl else None
    lib.wp_solve.argtypes = [p, ct.c_int, p]
    lib.wp_destroy.restype = None
    lib.wp_destroy.argtypes = [p]
    lib.wp_plan.argtypes = [ct.c_int, p, p, ct.c_int, p]
    lib.wp_plan.restype = p
    lib.wp_freeplan.argtypes = [p]
    lib.wp_freeplan.restype = None
    lib.wp_numeric.argtypes = [p, p]
    lib.wp_numeric.restype = p
    lib.wp_scatter.argtypes = [ct.c_int] + [p] * 6
    lib.wp_scatter.restype = ct.c_int
    lib.wp_numeric_float.argtypes = [p, p]
    lib.wp_numeric_float.restype = p
    lib.wp_solve_float.argtypes = [p, ct.c_int, p]
    lib.wp_solve_float.restype = ct.c_int if mkl else None
    lib.wp_free_float.argtypes = [p]
    lib.wp_free_float.restype = None
    return lib


class Factor:
    def __init__(self, matrix):
        self.handle = None
        self.lib = library()
        if self.lib is None:
            self.lu = splu(matrix.tocsc(), permc_spec="MMD_AT_PLUS_A")
        else:
            lower = sparse.tril(matrix, format="csc")
            lower.sort_indices()
            col = np.ascontiguousarray(lower.indptr, dtype=np.int64)
            self.handle = self.lib.wp_factor(
                matrix.shape[0],
                col.ctypes.data,
                lower.indices.ctypes.data,
                lower.data.ctypes.data,
            )
            if not self.handle:
                raise np.linalg.LinAlgError("Indefinite interface tangent")

    def solve(self, b):
        if self.lib is None:
            return self.lu.solve(b)
        x = np.array(b, dtype=float, order="C", copy=True)
        self.lib.wp_solve(self.handle, len(x), x.ctypes.data)
        return x

    def __del__(self):
        if self.handle:
            self.lib.wp_destroy(self.handle)


class InterfaceSolver:
    """Reuse symbolic factorization while the discovered contact graph fits."""

    def __init__(
        self, pattern, mixed=False, neighbors=None, deferred=False, metis=False
    ):
        self.natural = False
        self.custom_order = None
        self.metis = metis
        self.deferred = deferred
        self.corrected = 0
        self.rebuilt_after_correction = 0
        self.neighbors = neighbors
        self.mixed = mixed
        self.lib = library()
        self.handle = None
        self.base = None
        self.pattern = sparse.triu(pattern, format="csr")
        self.pattern.data[:] = 1.0
        self.structural_pattern = self.pattern.copy()
        self.fixed_bulk_pattern = False
        self.reserve = None
        self.analyses = 0
        self.ordering = np.empty(pattern.shape[0], dtype=np.int32)

    def build(self, bulk, contact):
        if self.handle:
            self.lib.wp_freeplan(self.handle)
            self.handle = None
        self.base = None
        refresh = self.reserve is not None and self.analyses % 18 == 0
        if refresh:
            self.pattern = self.structural_pattern.copy()
            envelope = self.reserve()
            if envelope is not None:
                halo = sparse.triu(envelope, format="csr")
                halo.data[:] = 1.0
                self.pattern = self.pattern.maximum(halo)
        if self.neighbors is not None:
            active = sparse.triu(contact, format="csr")
            active.data[:] = 1.0
            missing = active - active.multiply(self.pattern)
            if missing.nnz:
                halo = self.neighbors @ (missing + missing.T) @ self.neighbors
                halo = sparse.triu(halo, format="csr")
                halo.data[:] = 1.0
                self.pattern = self.pattern.maximum(halo)
        # A projected brick incidence graph already contains every possible
        # bulk entry, including inactive ones. Only the contact graph changes.
        for A in (contact,) if self.fixed_bulk_pattern else (bulk, contact):
            extra = sparse.triu(A, format="csr")
            extra.data[:] = 1.0
            self.pattern = self.pattern.maximum(extra)
        self.pattern.sort_indices()
        self.columns = np.ascontiguousarray(self.pattern.indptr, dtype=np.int64)
        self.rows = np.ascontiguousarray(self.pattern.indices, dtype=np.int32)
        if self.custom_order is not None:
            self.ordering[:] = self.custom_order(self.pattern)
        self.handle = self.lib.wp_plan(
            len(self.columns) - 1,
            self.columns.ctypes.data,
            self.rows.ctypes.data,
            3
            if self.natural
            else (
                1
                if self.custom_order is not None or (self.analyses % 12 and not refresh)
                else (2 if self.metis else 0)
            ),
            self.ordering.ctypes.data,
        )
        if not self.handle:
            raise RuntimeError("Symbolic factorization failed")
        self.analyses += 1

    def scatter(self, A, target):
        if (
            A.indices.dtype != np.int32
            or A.indptr.dtype != np.int32
            or A.data.dtype != np.float64
        ):
            raise ValueError(
                "Native tangent assembly requires float64 CSR with 32-bit indices"
            )
        A.sort_indices()
        return self.lib.wp_scatter(
            A.shape[0],
            self.columns.ctypes.data,
            self.rows.ctypes.data,
            A.indptr.ctypes.data,
            A.indices.ctypes.data,
            A.data.ctypes.data,
            target.ctypes.data,
        )

    def factor(self, bulk, contact):
        if self.lib is None:
            return Factor(bulk + contact)
        for _ in range(2):
            if self.handle is None:
                self.build(bulk, contact)
            if self.base is not bulk:
                self.base_values = np.zeros(len(self.rows))
                if self.scatter(bulk, self.base_values):
                    self.fixed_bulk_pattern = False
                    self.build(bulk, contact)
                    continue
                self.base = bulk
            data = self.base_values.copy()
            missing = self.scatter(contact, data)
            if missing and not (self.deferred and self.mixed and missing <= 4096):
                self.build(bulk, contact)
                continue
            if self.mixed:
                fp32 = data.astype(np.float32)
                handle = self.lib.wp_numeric_float(self.handle, fp32.ctypes.data)
                if handle:
                    return RefinedFactor(self, handle, bulk, contact, data, missing)
                if missing:
                    self.build(bulk, contact)
                    continue
            result = Factor.__new__(Factor)
            result.lib = self.lib
            result.handle = self.lib.wp_numeric(self.handle, data.ctypes.data)
            if not result.handle:
                raise np.linalg.LinAlgError("Indefinite current Schur complement")
            return result
        raise RuntimeError(
            "Failed to map the current tangent to its updated sparsity pattern"
        )

    def __del__(self):
        if self.handle:
            self.lib.wp_freeplan(self.handle)


class RefinedFactor:
    """Apply a float Cholesky with a double-precision residual certificate."""

    def __init__(self, plan, handle, bulk, contact, data, missing):
        self.missing = missing
        self.plan, self.handle = plan, handle
        self.bulk, self.contact, self.data = bulk, contact, data

    def solve(self, rhs):
        out = np.zeros_like(rhs)
        residual = rhs.copy()
        limit = max(1e-14, 2e-9 * np.linalg.norm(rhs))
        for _ in range(4):
            small = residual.astype(np.float32)
            self.plan.lib.wp_solve_float(self.handle, len(small), small.ctypes.data)
            out += small
            residual = rhs - self.bulk @ out - self.contact @ out
            if np.linalg.norm(residual) <= limit:
                if self.missing:
                    self.plan.corrected += 1
                return out
        if self.missing:
            # The preconditioner omitted weak, newly encountered off-pattern
            # entries. If the true Schur residual is too large, include them
            # in the symbolic graph and solve the complete current matrix.
            self.plan.rebuilt_after_correction += 1
            self.plan.build(self.bulk, self.contact)
            return self.plan.factor(self.bulk, self.contact).solve(rhs)
        double = Factor.__new__(Factor)
        double.lib = self.plan.lib
        double.handle = double.lib.wp_numeric(self.plan.handle, self.data.ctypes.data)
        if not double.handle:
            raise np.linalg.LinAlgError("Full-precision refactorization failed")
        return double.solve(rhs)

    def __del__(self):
        if self.handle:
            self.plan.lib.wp_free_float(self.handle)
