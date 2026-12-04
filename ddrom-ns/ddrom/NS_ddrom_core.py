from __future__ import annotations

import pickle
import time
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, Callable, List, Any
import numpy as np
import scipy.sparse as sp
from scipy.sparse import coo_matrix, bmat
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
import multiprocessing as mp
from multiprocessing import shared_memory
from sksparse.cholmod import analyze
import os

from fom.NS_fom_core import *


class _FixedPatternCholmodSolver:
    """Reuse CHOLMOD symbolic analysis for one fixed sparse pattern."""

    def __init__(self):
        self._factor = None
        self._shape = None
        self._indptr = None
        self._indices = None

        self.analysis_count = 0
        self.factorization_count = 0
        self.solve_count = 0

        self.preparation_seconds = 0.0
        self.analysis_seconds = 0.0
        self.factorization_seconds = 0.0
        self.substitution_seconds = 0.0

    @staticmethod
    def _canonical_lower_csc(H: sp.spmatrix) -> sp.csc_matrix:
        if not sp.issparse(H):
            raise TypeError("CHOLMOD requires a sparse matrix")
        if H.ndim != 2 or H.shape[0] != H.shape[1]:
            raise ValueError("CHOLMOD matrix must be square")

        H_lower = sp.tril(H, format="csc")
        H_lower.sum_duplicates()
        H_lower.sort_indices()
        if not np.all(np.isfinite(H_lower.data)):
            raise ValueError("CHOLMOD matrix contains non-finite values")
        return H_lower

    def _validate_or_store_pattern(self, H_lower: sp.csc_matrix) -> None:
        if self._factor is None:
            return

        same_pattern = (
            H_lower.shape == self._shape
            and np.array_equal(H_lower.indptr, self._indptr)
            and np.array_equal(H_lower.indices, self._indices)
        )
        if not same_pattern:
            raise RuntimeError(
                "solver='sparse' requires a fixed CSC sparsity pattern; "
                "the assembled reduced system pattern changed"
            )

    def solve(self, H: sp.spmatrix, rhs: np.ndarray) -> np.ndarray:
        prepare_start = time.perf_counter()
        H_lower = self._canonical_lower_csc(H)
        rhs_array = np.asarray(rhs, dtype=float)
        if rhs_array.shape != (H_lower.shape[0],):
            raise ValueError(
                "CHOLMOD right-hand side shape does not match the matrix"
            )
        if not np.all(np.isfinite(rhs_array)):
            raise ValueError("CHOLMOD right-hand side contains non-finite values")
        self._validate_or_store_pattern(H_lower)
        self.preparation_seconds += time.perf_counter() - prepare_start

        if self._factor is None:
            analysis_start = time.perf_counter()
            self.analysis_count += 1
            factor = analyze(
                H_lower,
                mode="supernodal",
                ordering_method="amd",
            )
            self.analysis_seconds += time.perf_counter() - analysis_start
            self._factor = factor
            self._shape = H_lower.shape
            self._indptr = H_lower.indptr.copy()
            self._indices = H_lower.indices.copy()

        factorization_start = time.perf_counter()
        self.factorization_count += 1
        self._factor.cholesky_inplace(H_lower, beta=0.0)
        self.factorization_seconds += (
            time.perf_counter() - factorization_start
        )

        substitution_start = time.perf_counter()
        self.solve_count += 1
        raw_solution = self._factor(rhs_array)
        self.substitution_seconds += time.perf_counter() - substitution_start

        solution = np.asarray(raw_solution, dtype=float).reshape(-1)
        if solution.shape != rhs_array.shape:
            raise RuntimeError("CHOLMOD returned a solution with invalid shape")
        if not np.all(np.isfinite(solution)):
            raise RuntimeError("CHOLMOD returned a non-finite solution")
        return solution


# preconditioner for cg
def _build_preconditioner(H: sp.spmatrix, kind: str = "jacobi",
                        ilu_drop_tol: float = 1e-4, ilu_fill_factor: float = 10.0,
                        blk_slices= None, block_shift: float = 0.0):
    """
    Returns (M, meta) where M is a LinearOperator approximating inv(H).

    kind:
    - "jacobi": diagonal preconditioner
    - "ilu": spilu-based
    - "block_jacobi": block-diagonal (fixed block size r_blk) using dense Cholesky per block (SPD assumed)
    - None/"none": no preconditioner

    Notes:
    - For block_jacobi, H is assumed SPD and r_blk must be provided.
    - block_shift optionally adds shift*I to each diagonal block for safety.
    """
    n = H.shape[0]
    meta = {"kind": kind}

    if kind is None or kind == "none":
        return None, meta

    if kind == "jacobi":
        d = H.diagonal()
        invd = 1.0 / np.maximum(np.abs(d), 1e-30)

        def mv(x):
            return invd * x

        M = sp.linalg.LinearOperator((n, n), matvec=mv, dtype=float)
        return M, meta

    if kind == "ilu":
        ilu = sp.linalg.spilu(H, drop_tol=ilu_drop_tol, fill_factor=ilu_fill_factor)

        def mv(x):
            return ilu.solve(x)

        M = sp.linalg.LinearOperator((n, n), matvec=mv, dtype=float)
        meta.update({"drop_tol": ilu_drop_tol, "fill_factor": ilu_fill_factor})
        return M, meta

    if kind == "block_jacobi":
        # CSR for fast block slicing
        Hcsr = H.tocsr() if not sp.isspmatrix_csr(H) else H

        # Precompute per-block Cholesky factors: D_i = L_i L_i^T
        L_blocks = []
        nb= len(blk_slices)
        for b in range(nb):
            s, e = blk_slices[b]
            D = Hcsr[s:e, s:e].toarray()
            if block_shift != 0.0:
                D = D + block_shift * np.eye(e-s)

            try:
                L = np.linalg.cholesky(D)
            except np.linalg.LinAlgError:
                # If something is slightly non-SPD numerically, add a tiny shift and retry
                eps = max(1e-14, 1e-12 * float(np.trace(D) / max(e-s, 1)))
                L = np.linalg.cholesky(D + eps * np.eye(e-s))
            L_blocks.append(L)

        def mv(x):
            y = np.empty_like(x)
            with threadpool_limits(limits=1):
                for b in range(nb):
                    s, e = blk_slices[b]
                    xi = x[s:e]
                    z = np.linalg.solve(L_blocks[b], xi)
                    y[s:e] = np.linalg.solve(L_blocks[b].T, z)
            return y

        M = sp.linalg.LinearOperator((n, n), matvec=mv, dtype=float)
        meta.update({"blk_slices": blk_slices, "n_blocks": nb, "block_shift": block_shift})
        return M, meta

    raise ValueError(f"Unknown preconditioner kind: {kind}")

# ============================================================
# 1) AE loader + direction subnets (UNCHANGED semantics)
# ============================================================

def build_np_sp_AE_with_dir_subnets(AE_file_path: str, rows_by_dir: Dict[int, np.ndarray]) -> dict:
    """
    Load scaled AE weights from file and build:
      - enc(x) -> a
      - dec(a) -> x_full
      - dec_jac_dir[d](a) -> (x_sub, Jg_sub)
    """
    with open(AE_file_path, "rb") as f:
        AE = pickle.load(f)

    # en_W1, en_b1 = AE["en_W1"], AE["en_b1"]
    # en_W2, en_b2 = AE["en_W2"], AE["en_b2"]
    # de_W1, de_b1 = AE["de_W1"], AE["de_b1"]
    # de_W2, de_b2 = sp.csr_matrix(AE["de_W2"]), AE["de_b2"]
    en_hidden_sizes = AE.get("en_hidden_sizes", [])
    if len(en_hidden_sizes) == 0:
        num_en_layers = 2
    else:
        num_en_layers = len(en_hidden_sizes) + 1
    en_W_b = [(AE[f"en_W{i+1}"], AE[f"en_b{i+1}"]) for i in range(num_en_layers)]
    de_W1, de_b1 = AE["de_W1"], AE["de_b1"]
    de_W2, de_b2 = sp.csr_matrix(AE["de_W2"]), AE["de_b2"]
    
    def sigmoid_np(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-x))

    # ---------- encoder / full decoder ----------
    # def encoder_np_forward(x: np.ndarray) -> np.ndarray:
    #     z1 = en_W1.dot(x) + en_b1
    #     a1 = z1 * sigmoid_np(z1)              # SiLU
    #     y = en_W2.dot(a1) + en_b2
    #     return y
    def encoder_np_forward(x: np.ndarray) -> np.ndarray:
        curr_h = x
        for i in range(num_en_layers):
            W, b = en_W_b[i]
            curr_h = W.dot(curr_h) + b
            if i < num_en_layers - 1:
                curr_h = curr_h * sigmoid_np(curr_h)
        return curr_h

    def decoder_sp_forward(a: np.ndarray) -> np.ndarray:
        z1 = de_W1.dot(a) + de_b1
        a1 = z1 * sigmoid_np(z1)              # SiLU
        y = de_W2.dot(a1) + de_b2
        return y

    # ---------- build dir subnets ----------
    def _build_dec_jac_subnet(rows: np.ndarray):
        rows = np.asarray(rows, dtype=int)

        # output row subset
        W2r = de_W2[rows, :]          # (m_sub, H) CSR
        b2r = de_b2[rows]

        # hidden subset: nonzero columns
        hidden_idx = np.unique(W2r.indices).astype(int)

        # reduced layers
        W1s = de_W1[hidden_idx, :]            # (Hs, r)
        b1s = de_b1[hidden_idx]               # (Hs,)
        W2s = W2r[:, hidden_idx]              # (m_sub, Hs)

        def dec_jac_sub(a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            z1 = W1s.dot(a) + b1s
            sigma = sigmoid_np(z1)
            a1 = z1 * sigma
            y = W2s.dot(a1) + b2r

            deriv = sigma + a1 * (1.0 - sigma)        # (Hs,)
            G = deriv[:, None] * W1s                   # (Hs, r)  row-scaling
            Jg = W2s.dot(G)                            # (m_sub, r)  sparse @ dense
            return y, Jg

        meta = {"rows": rows, "hidden_idx": hidden_idx, "Hs": int(hidden_idx.size)}
        return dec_jac_sub, meta

    dec_jac_dir: Dict[int, Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]] = {}
    meta_dir: Dict[int, dict] = {}

    for d, rows in rows_by_dir.items():
        fn, meta = _build_dec_jac_subnet(rows)
        dec_jac_dir[int(d)] = fn
        meta_dir[int(d)] = meta

    return {
        "enc": encoder_np_forward,
        "dec": decoder_sp_forward,
        "dec_jac_dir": dec_jac_dir,
        "meta_dir": meta_dir,
    }, de_W1.shape[1]

# ============================================================
# Dense AEloader + direction subnets (UNCHANGED semantics)
# ============================================================
def build_np_dense_AE_with_dir_subnets(AE_file_path: str, rows_by_dir: Dict[int, np.ndarray]) -> Tuple[dict, int]:
    with open(AE_file_path, "rb") as f:
        AE = pickle.load(f)

    activation = AE["activation"]
    enc_layers = AE["encoder_layers"]
    dec_layers = AE["decoder_layers"]

    def sigmoid_np(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-x))
    
    def mlp_forward_np(
        x: np.ndarray,
        layers: List[Dict[str, np.ndarray]],
        activation: str = "silu",) -> np.ndarray:

        h = x
        n_layers = len(layers)
        for i, layer in enumerate(layers):
            W = layer["W"]
            b = layer["b"]
            h = W.dot(h) + b

            is_last = (i == n_layers - 1)
            if not is_last:
                if activation.lower() == "silu":
                    h = h * sigmoid_np(h)
                else:
                    raise ValueError(f"Unsupported activation={activation}")
        return h

    def decoder_forward_and_jacobian_np(
        a: np.ndarray,
        dec_layers: List[Dict[str, np.ndarray]],
        activation: str = "silu",
        output_rows: Optional[np.ndarray] = None,) -> Tuple[np.ndarray, np.ndarray]:

        if activation.lower() != "silu":
            raise ValueError(f"Unsupported activation={activation}")
        n_layers = len(dec_layers)
        if n_layers < 1:
            raise ValueError("dec_layers must contain at least one layer.")
        h = a
        s_list: List[np.ndarray] = []
        h_list: List[np.ndarray] = [a]

        for i in range(n_layers - 1):
            W = dec_layers[i]["W"]
            b = dec_layers[i]["b"]
            z = W.dot(h) + b
            s = sigmoid_np(z)
            h = z * s

            s_list.append(s)
            h_list.append(h)

        W_last = dec_layers[-1]["W"]
        b_last = dec_layers[-1]["b"]

        if output_rows is None:
            W_out = W_last
            b_out = b_last
        else:
            rows = np.asarray(output_rows, dtype=int)
            W_out = W_last[rows, :]
            b_out = b_last[rows]

        y = W_out.dot(h) + b_out

        J = W_out.copy()
        for i in reversed(range(n_layers - 1)):
            W = dec_layers[i]["W"]
            s = s_list[i]
            h = h_list[i + 1]
            deriv = s + h * (1.0 - s)
            J = J * deriv[np.newaxis, :]
            J = J.dot(W)
        return y, J

    def encoder_np_forward(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        return mlp_forward_np(x, enc_layers, activation=activation)

    def decoder_np_forward(a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.float32)
        return mlp_forward_np(a, dec_layers, activation=activation)

    def _build_dec_jac_subnet(rows: np.ndarray):
        rows = np.asarray(rows, dtype=int)

        def dec_jac_sub(a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            a = np.asarray(a, dtype=np.float32)
            y_sub, Jg_sub = decoder_forward_and_jacobian_np(
                a,
                dec_layers,
                activation=activation,
                output_rows=rows,
            )
            return y_sub, Jg_sub

        meta = {"rows": rows, "n_rows": int(rows.size)}
        return dec_jac_sub, meta

    dec_jac_dir: Dict[int, Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]] = {}
    meta_dir: Dict[int, dict] = {}

    for d, rows in rows_by_dir.items():
        fn, meta = _build_dec_jac_subnet(rows)
        dec_jac_dir[int(d)] = fn
        meta_dir[int(d)] = meta

    latent_dim = dec_layers[0]["W"].shape[1]

    return {
        "enc": encoder_np_forward,
        "dec": decoder_np_forward,
        "dec_jac_dir": dec_jac_dir,
        "meta_dir": meta_dir,
    }, latent_dim

def build_np_MoE_with_dir_subnets(
    moe_file: str,
    rows_by_dir: Dict[int, np.ndarray],
) -> Tuple[Dict[str, Any], int]:
    
    def sigmoid_np(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-x))
    
    def softmax_np(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        x_shift = x - np.max(x, axis=-1, keepdims=True)
        ex = np.exp(x_shift)
        return ex / np.sum(ex, axis=-1, keepdims=True)
    
    def numpy_activation(x: np.ndarray, name: str) -> np.ndarray:
        name = name.lower()
        if name == "relu":
            return np.maximum(x, 0.0)
        if name == "tanh":
            return np.tanh(x)
        if name == "silu":
            return x * sigmoid_np(x)
        if name == "gelu":
            return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))
        if name == "elu":
            return np.where(x > 0.0, x, np.exp(x) - 1.0)
        if name == "leaky_relu":
            return np.where(x > 0.0, x, 0.01 * x)
        raise ValueError(f"Unsupported activation: {name}")

    def numpy_mlp_forward(
        x: np.ndarray,
        layers: List[Dict[str, np.ndarray]],
        activation: str,
    ) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        squeeze_back = False
        if x.ndim == 1:
            x = x[None, :]
            squeeze_back = True
        h = x
        n_layers = len(layers)
        for i, layer in enumerate(layers):
            W = layer["W"]
            b = layer["b"]
            h = h @ W.T
            if b is not None:
                h = h + b
            if i != n_layers - 1:
                h = numpy_activation(h, activation)
        if squeeze_back:
            h = h[0]
        return h


    with open(moe_file, "rb") as f:
        moe = pickle.load(f)

    activation = moe["activation"]
    encoder_layers = moe["encoder_layers"]

    Wr = np.asarray(moe["router"]["W"], dtype=np.float32)
    br = moe["router"]["b"]
    if br is not None:
        br = np.asarray(br, dtype=np.float32)

    experts_full = []
    for expert in moe["experts"]:
        experts_full.append({
            "W": np.asarray(expert["W"], dtype=np.float32),
            "b": None if expert["b"] is None else np.asarray(expert["b"], dtype=np.float32),
        })

    latent_dim = int(moe["latent_dim"])
    num_experts = int(moe["num_experts"])

    def encoder_np_forward(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        return numpy_mlp_forward(x, encoder_layers, activation=activation)

    def decoder_np_forward(z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float32)
        squeeze_back = False
        if z.ndim == 1:
            z = z[None, :]
            squeeze_back = True

        logits = z @ Wr.T
        if br is not None:
            logits = logits + br
        probs = softmax_np(logits)

        expert_outs = []
        for expert in experts_full:
            y_e = z @ expert["W"].T
            if expert["b"] is not None:
                y_e = y_e + expert["b"]
            expert_outs.append(y_e)

        all_outputs = np.stack(expert_outs, axis=1)
        y = np.sum(probs[:, :, None] * all_outputs, axis=1)

        if squeeze_back:
            y = y[0]
        return y

    dec_jac_dir: Dict[int, Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]] = {}
    meta_dir: Dict[int, Dict[str, Any]] = {}

    for d, rows_in in rows_by_dir.items():
        rows = np.asarray(rows_in, dtype=np.int64).reshape(-1)

        experts_sub = []
        for expert in experts_full:
            We_sub = expert["W"][rows, :]
            be_sub = None if expert["b"] is None else expert["b"][rows]
            experts_sub.append({
                "W": We_sub,
                "b": be_sub,
            })

        def _make_dec_jac_subnet(
            experts_sub_local: List[Dict[str, np.ndarray]],
            rows_local: np.ndarray,
        ):
            def dec_jac_sub(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                z = np.asarray(z, dtype=np.float32).reshape(-1)

                logits = Wr @ z
                if br is not None:
                    logits = logits + br
                probs = softmax_np(logits)

                Y_cols = []
                Wbar = np.zeros_like(experts_sub_local[0]["W"])

                for e in range(num_experts):
                    We = experts_sub_local[e]["W"]
                    be = experts_sub_local[e]["b"]
                    y_e = We @ z
                    if be is not None:
                        y_e = y_e + be
                    Y_cols.append(y_e)
                    Wbar += probs[e] * We

                Y = np.column_stack(Y_cols)
                y_sub = Y @ probs

                S = np.diag(probs) - np.outer(probs, probs)
                Jg_sub = Wbar + Y @ S @ Wr
                return y_sub, Jg_sub

            meta = {
                "rows": rows_local,
                "n_rows": int(rows_local.size),
                "latent_dim": int(latent_dim),
            }
            return dec_jac_sub, meta

        fn, meta = _make_dec_jac_subnet(experts_sub, rows)
        dec_jac_dir[int(d)] = fn
        meta_dir[int(d)] = meta

    bundle = {
        "enc": encoder_np_forward,
        "dec": decoder_np_forward,
        "dec_jac_dir": dec_jac_dir,
        "meta_dir": meta_dir,
    }
    return bundle, latent_dim

@dataclass
class VarSeparatedManifoldPack:
    """
    Var-separated manifold interface for u/v/p.
    """
    u: dict
    v: dict
    p: dict
    r_u: int
    r_v: int
    r_p: int

    kclus_models: Optional[Dict[str, Any]] = None
    # ksub_models: Optional[Dict[str, Any]] = None

def make_linear_manifold_with_dir_subnets(Phi: np.ndarray, mu: Optional[np.ndarray], rows_by_dir: Dict[int, np.ndarray]) -> dict:
    """
    Wrap POD basis as the same manifold interface used by AE.
    """
    Phi = np.asarray(Phi)
    mu_arr = np.zeros(Phi.shape[0]) if mu is None else np.asarray(mu)

    def enc(x: np.ndarray) -> np.ndarray:
        return Phi.T @ (x - mu_arr)

    def dec(a: np.ndarray) -> np.ndarray:
        return Phi @ a + mu_arr

    dec_jac_dir: Dict[int, Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]] = {}
    meta_dir: Dict[int, dict] = {}

    for d, rows in rows_by_dir.items():
        rows = np.asarray(rows, dtype=int)
        Phi_r = Phi[rows, :]
        mu_r = mu_arr[rows]

        def _make_dir_fn(Phi_r_in: np.ndarray, mu_r_in: np.ndarray):
            def dec_jac_sub(a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                y = Phi_r_in @ a + mu_r_in
                Jg = Phi_r_in
                return y, Jg
            return dec_jac_sub

        dec_jac_dir[int(d)] = _make_dir_fn(Phi_r, mu_r)
        meta_dir[int(d)] = {"rows": rows, "r": int(Phi_r.shape[1]), "m_sub": int(rows.size)}

    return {"enc": enc, "dec": dec, "dec_jac_dir": dec_jac_dir, "meta_dir": meta_dir}

def kclus_assign_and_encode(
    x: np.ndarray,
    mus_feat: np.ndarray,   # (K, Nr)
    mu_next: np.ndarray,    # (K, Nr)
    Phis: list[np.ndarray],       # (K, Nr, rk)
) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """
    Assign cluster by distance to mus_feat, then encode x using (mu_next, Phi) of that cluster.
    Returns: (k_best, mu_sel, Phi_sel, a0)
    """
    x = np.asarray(x, dtype=float).ravel()
    mus_feat = np.asarray(mus_feat, dtype=float)
    mu_next  = np.asarray(mu_next, dtype=float)
    # Phis     = np.asarray(Phis, dtype=float)

    K, Nr = mus_feat.shape
    if x.size != Nr:
        raise ValueError(f"x has size {x.size}, expected Nr={Nr}")
    if mu_next.shape != (K, Nr):
        raise ValueError(f"mu_next shape mismatch: expected {(K, Nr)}, got {mu_next.shape}")

    # distance-only assignment in feature space
    # d2[k] = ||x - mus_feat[k]||^2
    diff = mus_feat - x[None, :]
    d2 = np.sum(diff * diff, axis=1)
    k_best = int(np.argmin(d2))

    mu_sel = mu_next[k_best, :]
    Phi_sel = Phis[k_best]   # (Nr, rk)
    a0 = Phi_sel.T @ (x - mu_sel)

    return k_best, mu_sel, Phi_sel, a0

def build_per_block_linear_models_from_kclus(
    part,
    mus_feat: List[np.ndarray],   # (K,Nr)
    mu_next: List[np.ndarray],    # (K,Nr)
    Phis: List[np.ndarray],       # (K,Nr,r_k)
    x_blocks: List[np.ndarray],
) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray, List[np.ndarray]]:

    Nd = part.Nd
    if len(x_blocks) != Nd:
        raise ValueError(f"x_blocks must have length Nd={Nd}, got {len(x_blocks)}.")

    mus_feat = np.asarray(mus_feat, dtype=float)
    mu_next  = np.asarray(mu_next, dtype=float)
    # Phis     = np.asarray(Phis, dtype=float)

    K, Nr = mus_feat.shape

    k_by_blk = np.empty(Nd, dtype=np.int32)
    a_by_blk: List[np.ndarray] = [None] * Nd  # type: ignore
    Phi_sel_by_blk: List[np.ndarray] = [None] * Nd  # type: ignore
    mu_sel_by_blk:  List[np.ndarray] = [None] * Nd  # type: ignore

    for sid in range(Nd):
        x = np.asarray(x_blocks[sid], dtype=float).ravel()
        if x.size != Nr:
            raise ValueError(f"sid={sid}: x size {x.size} != Nr={Nr}")

        k_best, mu_sel, Phi_sel, a0 = kclus_assign_and_encode(x, mus_feat, mu_next, Phis)

        k_by_blk[sid] = int(k_best)
        a_by_blk[sid] = a0
        Phi_sel_by_blk[sid] = np.asarray(Phi_sel, dtype=float)
        mu_sel_by_blk[sid]  = np.asarray(mu_sel, dtype=float)

    return mu_sel_by_blk, Phi_sel_by_blk, k_by_blk, a_by_blk

# def ksub_assign_and_encode(x: np.ndarray,
#                           mu_list: List[np.ndarray],
#                           Phi_list: List[np.ndarray]) -> Tuple[int, np.ndarray]:

#     x = np.asarray(x, dtype=float)
#     K = len(mu_list)
#     if K == 0:
#         raise ValueError("Empty k-subspace model.")

#     best_k = 0
#     best_score = np.inf
#     best_score_true = np.inf
#     best_a: Optional[np.ndarray] = None

#     for k in range(K):
#         mu = np.asarray(mu_list[k], dtype=float)
#         # Phi = np.asarray(Phi_list[k], dtype=float)
#         d = x - mu
#         # a = Phi.T @ d
#         # score = float(d @ d) - float(a @ a)  # x^2 - a^2 trick
#         # r = d - Phi @ a
#         # score = float(r @ r)
#         score = float(d @ d)

#         if score < best_score:
#             best_score = score
#             best_k = k
#             # best_a = a

#     # assert best_a is not None
#     # return int(best_k), best_a
#     return int(best_k), Phi_list[best_k].T@(x - mu_list[best_k]) 

# def build_per_block_linear_models_from_ksub(
#     part,
#     mus: List[np.ndarray],
#     Phis: List[np.ndarray],
#     x_blocks: List[np.ndarray],
# ) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray, List[np.ndarray]]:

#     Nd = part.Nd
#     if len(x_blocks) != Nd:
#         raise ValueError(f"x_blocks must have length Nd={Nd}, got {len(x_blocks)}.")

#     k_by_blk = np.empty(Nd, dtype=np.int32)
#     a_by_blk: List[np.ndarray] = [None] * Nd  # type: ignore
#     Phi_sel_by_blk: List[np.ndarray] = [None] * Nd  # type: ignore
#     mu_sel_by_blk:  List[np.ndarray] = [None] * Nd  # type: ignore

#     # sid_dbg = 0
#     for sid in range(Nd):
#         x = x_blocks[sid]
#         # if sid == sid_dbg:
#         #     k_best, a_best, dbg = ksub_assign_and_encode_debug(
#         #         x, mus, Phis,
#         #         tag=f"field=u sid={sid}",
#         #         topk=5,
#         #         check_orth=True,
#         #         print_each_k=True,
#         #     )
#         # else: 
#         #     k_best, a_best = ksub_assign_and_encode(x, mus, Phis)  # your fast scoring version
#         k_best, a_best = ksub_assign_and_encode(x, mus, Phis)  # your fast scoring version
#         k_by_blk[sid] = int(k_best)
#         a_by_blk[sid] = a_best
#         Phi_sel_by_blk[sid] = np.asarray(Phis[int(k_best)], dtype=float)
#         mu_sel_by_blk[sid]  = np.asarray(mus[int(k_best)], dtype=float)

#     return mu_sel_by_blk, Phi_sel_by_blk, k_by_blk, a_by_blk

def make_linear_manifold_with_dir_subnets_by_blk(
    part: DDPartition,
    mu_by_blk: List[np.ndarray],
    Phi_by_blk: List[np.ndarray],
) -> List[dict]:

    Nd = len(mu_by_blk)
    mani_by_i: List[dict] = [None] * Nd  # type: ignore

    rows_by_dir=part.lidx_template_by_dir

    for i in range(Nd):
        m = part.maps[i]

        # Build map: direction d -> block id j (including d=0 -> i)
        j_by_dir = {}
        for j, d in m.pattern_by_blk.items():
            j_by_dir[int(d)] = int(j)

        # enc/dec: (optional) typically use block i's own model.
        mu_i = np.asarray(mu_by_blk[i], dtype=float) #TODO: if mu is None,
        Phi_i = np.asarray(Phi_by_blk[i], dtype=float)

        def enc(x, mu=mu_i, Phi=Phi_i):
            x = np.asarray(x, dtype=float)
            return Phi.T @ (x - mu)

        def dec(a, mu=mu_i, Phi=Phi_i):
            a = np.asarray(a, dtype=float)
            return mu + Phi @ a

        dec_jac_dir: Dict[int, Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]] = {}
        meta_dir: Dict[int, dict] = {}

        for d, rows in rows_by_dir.items():
            d = int(d)
            rows_local = np.asarray(rows, dtype=int).copy()

            if d not in j_by_dir:
                # Choose to skip or raise if direction d has no neighbor (unlikely for periodic domains).
                raise RuntimeError(f"[make_linear_manifold] sid={i} missing neighbor for dir={d}")

            j = j_by_dir[d]
            mu_j = np.asarray(mu_by_blk[j], dtype=float)
            Phi_j = np.asarray(Phi_by_blk[j], dtype=float)

            # (Recommended) For POD, Jg_sub is independent of a, so precompute and capture it.
            Jg_sub = Phi_j[rows_local, :]

            def dec_jac_dir_fn(a: np.ndarray, mu=mu_j, Jg=Jg_sub, rows=rows_local):
                a = np.asarray(a, dtype=float)
                y_sub = mu[rows] + Jg @ a
                return y_sub, Jg

            dec_jac_dir[d] = dec_jac_dir_fn
            meta_dir[d] = {
                "rows": rows_local,
                "neighbor_j": j,
                "r": int(Phi_j.shape[1]),
                "m_sub": int(rows_local.size),
            }

        mani_by_i[i] = {"enc": enc, "dec": dec, "dec_jac_dir": dec_jac_dir, "meta_dir": meta_dir}

    return mani_by_i


# ============================================================
# 2) Partition & index maps
# ============================================================

@dataclass
class SubdomainMap:
    S_i: np.ndarray
    rows_i: np.ndarray
    blk_of_S: np.ndarray
    loc_of_S: np.ndarray
    pattern_by_blk: Dict[int, int]
    cols_by_blk: Optional[Dict[int, np.ndarray]] = None
    active_blks: Optional[np.ndarray] = None


class DDPartition:
    """
    Uniform grid partition of N=nx*ny (C-order flatten) into (nsub_x x nsub_y) blocks.
    Periodic BC in stencil expansion for S_i.
    """
    def __init__(self, nx: int, ny: int, nsub_x: int, nsub_y: int):
        self.nx, self.ny = int(nx), int(ny)
        self.N = self.nx * self.ny
        self.nsub_x, self.nsub_y = int(nsub_x), int(nsub_y)
        self.Nd = self.nsub_x * self.nsub_y

        bx = np.linspace(0, self.nx, self.nsub_x + 1, dtype=int)
        by = np.linspace(0, self.ny, self.nsub_y + 1, dtype=int)

        owner = np.empty((self.nx, self.ny), dtype=int)
        for ix in range(self.nsub_x):
            for iy in range(self.nsub_y):
                i0, i1 = bx[ix], bx[ix + 1]
                j0, j1 = by[iy], by[iy + 1]
                sid = iy + ix * self.nsub_y
                owner[i0:i1, j0:j1] = sid
        self.owner = owner
        owner_flat = owner.ravel(order="C")

        self.rows: List[np.ndarray] = []
        for sid in range(self.Nd):
            idxs = np.flatnonzero(owner_flat == sid)
            self.rows.append(idxs.astype(int))

        self.S: List[np.ndarray] = []
        for sid in range(self.Nd):
            rows_i = self.rows[sid]
            neigh = set(rows_i.tolist())
            for k in rows_i:
                i, j = divmod(int(k), self.ny)
                nbs = [
                    ((i - 1) % self.nx, j),
                    ((i + 1) % self.nx, j),
                    (i, (j - 1) % self.ny),
                    (i, (j + 1) % self.ny),
                ]
                for (ii, jj) in nbs:
                    neigh.add(ii * self.ny + jj)
            self.S.append(np.array(sorted(neigh), dtype=int))

        self.pos_in_rows: List[np.ndarray] = []
        for sid in range(self.Nd):
            pos = -np.ones(self.N, dtype=int)
            r = self.rows[sid]
            pos[r] = np.arange(r.size, dtype=int)
            self.pos_in_rows.append(pos)

        self.row_pos_in_S: List[np.ndarray] = []
        for sid in range(self.Nd):
            S_i = self.S[sid]
            rows_i = self.rows[sid]
            pos = np.searchsorted(S_i, rows_i)
            self.row_pos_in_S.append(pos.astype(int))

        self.lidx_template_by_dir: Dict[int, np.ndarray] = {}
        self._lidx_template_done = False

        self.maps: List[SubdomainMap] = []
        for sid in range(self.Nd):
            S_i = self.S[sid]
            blk_of_S = owner_flat[S_i]
            loc_of_S = np.array([self.pos_in_rows[int(j)][int(g)] for j, g in zip(blk_of_S, S_i)], dtype=int)

            cand_blks = self.neighbor_sids_5pt(sid)

            real_blks = np.unique(blk_of_S)
            missing = real_blks[~np.isin(real_blks, cand_blks)]
            if missing.size > 0:
                raise RuntimeError(
                    f"[DDPartition] neighbor set too small for sid={sid}. "
                    f"missing blocks={missing}, cand_blks={cand_blks}, real_blks={real_blks}"
                )

            pattern_by_blk: Dict[int, int] = {}
            cols_by_blk: Dict[int, np.ndarray] = {}
            active_blks: List[int] = []

            for j in cand_blks:
                cols = np.flatnonzero(blk_of_S == j)
                if cols.size == 0:
                    continue

                d = self.dir_id_from_sid_j(sid, int(j))
                pattern_by_blk[int(j)] = int(d)
                cols_by_blk[int(j)] = cols.astype(int)
                lidx = loc_of_S[cols].astype(int)
                active_blks.append(int(j))

                if not self._lidx_template_done:
                    if int(d) not in self.lidx_template_by_dir:
                        self.lidx_template_by_dir[int(d)] = lidx
                        if len(self.lidx_template_by_dir) == 5:
                            self._lidx_template_done = True

            active_arr = np.array(sorted(active_blks), dtype=int)

            self.maps.append(SubdomainMap(
                S_i=S_i,
                rows_i=self.rows[sid],
                blk_of_S=blk_of_S,
                loc_of_S=loc_of_S,
                pattern_by_blk=pattern_by_blk,
                cols_by_blk=cols_by_blk,
                active_blks=active_arr,
            ))

    def sid_to_ij(self, sid: int) -> Tuple[int, int]:
        ix = sid // self.nsub_y
        iy = sid % self.nsub_y
        return int(ix), int(iy)

    def ij_to_sid(self, ix: int, iy: int) -> int:
        return int(iy + ix * self.nsub_y)

    def neighbor_sids_5pt(self, sid: int) -> np.ndarray:
        ix, iy = self.sid_to_ij(sid)
        cand = [(ix, iy), (ix - 1, iy), (ix + 1, iy), (ix, iy - 1), (ix, iy + 1)]
        out: List[int] = []
        for a, b in cand:
            a %= self.nsub_x
            b %= self.nsub_y
            out.append(self.ij_to_sid(a, b))
        return np.unique(np.array(out, dtype=int))

    def dir_id_from_sid_j(self, sid: int, j: int) -> int:
        if j == sid:
            return 0

        ix, iy = self.sid_to_ij(sid)
        jx, jy = self.sid_to_ij(j)
        dx = jx - ix
        dy = jy - iy

        # An axis with only one tile has no inter-tile offset.
        if self.nsub_x > 1:
            if dx == self.nsub_x - 1:
                dx = -1
            if dx == -(self.nsub_x - 1):
                dx = +1
        if self.nsub_y > 1:
            if dy == self.nsub_y - 1:
                dy = -1
            if dy == -(self.nsub_y - 1):
                dy = +1

        if dx == -1 and dy == 0:
            return 1
        if dx == +1 and dy == 0:
            return 2
        if dx == 0 and dy == -1:
            return 3
        if dx == 0 and dy == +1:
            return 4

        raise RuntimeError(
            f"[DDPartition] unexpected neighbor offset: sid={sid}({ix},{iy}), j={j}({jx},{jy}), dx={dx}, dy={dy}"
        )


# ============================================================
# 3) Local residual/Jac (NS)
# ============================================================

def local_derivative_slices(Dx: sp.spmatrix, Dy: sp.spmatrix, rows_i: np.ndarray, S_i: np.ndarray,
                            tauLap: Optional[sp.spmatrix] = None):
    Dx_loc = Dx[rows_i, :][:, S_i].tocsr()
    Dy_loc = Dy[rows_i, :][:, S_i].tocsr()
    if tauLap is not None:
        tauLap_loc = tauLap[rows_i, :][:, S_i].tocsr()
        return Dx_loc, Dy_loc, tauLap_loc
    return Dx_loc, Dy_loc, None


def local_A_slice(A: sp.spmatrix, rows_i: np.ndarray, S_i: np.ndarray):
    return A[rows_i, :][:, S_i].tocsr()


def build_local_residual_and_jac(
    u_S: np.ndarray, v_S: np.ndarray, p_S: np.ndarray,
    un_dt_rows: np.ndarray, vn_dt_rows: np.ndarray, fx_rows: np.ndarray, fy_rows: np.ndarray,
    Dx_loc: sp.csr_matrix, Dy_loc: sp.csr_matrix, A_loc: sp.csr_matrix,
    row_sel_in_S: np.ndarray,
    tauLap_loc: Optional[sp.csr_matrix] = None,
) -> Tuple[np.ndarray, sp.csr_matrix]:
    nr = int(Dx_loc.shape[0])
    ns = int(u_S.size)

    u_rows = u_S[row_sel_in_S]
    v_rows = v_S[row_sel_in_S]

    Dxu = Dx_loc @ u_S
    Dyu = Dy_loc @ u_S
    Dxv = Dx_loc @ v_S
    Dyv = Dy_loc @ v_S

    diag_u = sp.diags(u_rows, 0, shape=(nr, nr))
    diag_v = sp.diags(v_rows, 0, shape=(nr, nr))

    def rowdiag_in_S(values: np.ndarray, row_sel: np.ndarray, ns_: int) -> sp.csr_matrix:
        r = np.arange(values.size, dtype=int)
        c = row_sel.astype(int)
        return coo_matrix((values, (r, c)), shape=(values.size, ns_)).tocsr()

    Dxu_inS = rowdiag_in_S(Dxu, row_sel_in_S, ns)
    Dyu_inS = rowdiag_in_S(Dyu, row_sel_in_S, ns)
    Dxv_inS = rowdiag_in_S(Dxv, row_sel_in_S, ns)
    Dyv_inS = rowdiag_in_S(Dyv, row_sel_in_S, ns)

    C_loc = (diag_u @ Dx_loc) + (diag_v @ Dy_loc)

    Rmu = (A_loc @ u_S) + (Dx_loc @ p_S) + (C_loc @ u_S) + (-un_dt_rows - fx_rows)
    Rmv = (A_loc @ v_S) + (Dy_loc @ p_S) + (C_loc @ v_S) + (-vn_dt_rows - fy_rows)

    if tauLap_loc is not None:
        Rinc = (Dx_loc @ u_S) + (Dy_loc @ v_S) - (tauLap_loc @ p_S)
    else:
        Rinc = (Dx_loc @ u_S) + (Dy_loc @ v_S)

    r_loc = np.concatenate([Rmu, Rmv, Rinc])

    Ju_u = A_loc + Dxu_inS + C_loc
    Ju_v = Dyu_inS
    Ju_p = Dx_loc

    Jv_u = Dxv_inS
    Jv_v = A_loc + Dyv_inS + C_loc
    Jv_p = Dy_loc

    Ji_u = Dx_loc
    Ji_v = Dy_loc
    Ji_p = (-tauLap_loc) if (tauLap_loc is not None) else sp.csr_matrix((nr, ns))

    J_loc = bmat([
        [Ju_u, Ju_v, Ju_p],
        [Jv_u, Jv_v, Jv_p],
        [Ji_u, Ji_v, Ji_p],
    ], format="csr")

    return r_loc, J_loc

class NSLocalOpsAdapter:
    def __init__(
        self,
        part: DDPartition,
        Dx: sp.csr_matrix, Dy: sp.csr_matrix, A: sp.csr_matrix,
        build_local_residual_and_jac_fn: Callable[..., Tuple[np.ndarray, sp.csr_matrix]],
        tauLap: Optional[sp.csr_matrix] = None,
    ):
        self.part = part
        self.Dx, self.Dy, self.A = Dx, Dy, A
        self.tauLap = tauLap
        self._build = build_local_residual_and_jac_fn

        self.un: Optional[np.ndarray] = None
        self.vn: Optional[np.ndarray] = None
        self.fx: Optional[np.ndarray] = None
        self.fy: Optional[np.ndarray] = None
        self.dt: Optional[float] = None

        self.Dx_loc: List[sp.csr_matrix] = []
        self.Dy_loc: List[sp.csr_matrix] = []
        self.A_loc: List[sp.csr_matrix] = []
        self.tauLap_loc: List[Optional[sp.csr_matrix]] = []

        for sid in range(part.Nd):
            rows_i = part.maps[sid].rows_i
            S_i = part.maps[sid].S_i
            Dx_loc, Dy_loc, tauLap_loc = local_derivative_slices(Dx, Dy, rows_i, S_i, tauLap)
            A_loc = local_A_slice(A, rows_i, S_i)
            self.Dx_loc.append(Dx_loc)
            self.Dy_loc.append(Dy_loc)
            self.A_loc.append(A_loc)
            self.tauLap_loc.append(tauLap_loc)

        self.row_sel_in_S = part.row_pos_in_S

    def set_state(self, un: np.ndarray, vn: np.ndarray, fx: np.ndarray, fy: np.ndarray, dt: float):
        self.un, self.vn, self.fx, self.fy, self.dt = un, vn, fx, fy, float(dt)

    def residual_jacobian(self, i: int, z_i: np.ndarray) -> Tuple[np.ndarray, sp.csr_matrix]:
        if self.un is None or self.vn is None or self.fx is None or self.fy is None or self.dt is None:
            raise RuntimeError("[NSLocalOpsAdapter] set_state(...) must be called before residual_jacobian().")

        S_i = self.part.maps[i].S_i
        ns = int(S_i.size)
        uS, vS, pS = z_i[:ns], z_i[ns:2 * ns], z_i[2 * ns:3 * ns]

        rows_i = self.part.maps[i].rows_i

        un_rows = self.un.ravel(order="C")[rows_i] / self.dt
        vn_rows = self.vn.ravel(order="C")[rows_i] / self.dt
        fx_rows = self.fx.ravel(order="C")[rows_i]
        fy_rows = self.fy.ravel(order="C")[rows_i]

        return self._build(
            uS, vS, pS,
            un_rows, vn_rows, fx_rows, fy_rows,
            self.Dx_loc[i], self.Dy_loc[i], self.A_loc[i],
            self.row_sel_in_S[i],
            self.tauLap_loc[i],
        )


# ============================================================
# 4) mp_shm helpers
# ============================================================

_G_ROM = None
_G_ARR: Dict[str, np.ndarray] = {}
_G_SHM: Dict[str, shared_memory.SharedMemory] = {}

def _mp_init_worker(rom_obj, shm_meta, threadpool):
    threadpool_limits(limits=threadpool)

    global _G_ROM, _G_ARR, _G_SHM
    _G_ROM = rom_obj
    _G_ARR = {}
    _G_SHM = {}

    for k, meta in shm_meta.items():
        shm = shared_memory.SharedMemory(name=meta["name"])
        arr = np.ndarray(meta["shape"], dtype=np.dtype(meta["dtype"]), buffer=shm.buf)
        _G_SHM[k] = shm
        _G_ARR[k] = arr

    lo = _G_ROM.local_ops
    lo.un = _G_ARR["un"]
    lo.vn = _G_ARR["vn"]
    lo.fx = _G_ARR["fx"]
    lo.fy = _G_ARR["fy"]
    lo.dt = float(_G_ARR["dt"][0])  # A3: float copy

def _mp_worker_local_reduced_system(i):
    rcur = int(_G_ARR["rtot_cur"][0])
    ahat = _G_ARR["ahat"][:rcur]
    return _G_ROM.local_reduced_system(int(i), ahat)

def _mp_worker_set_dt(_):
    dt = float(_G_ARR["dt"][0])
    _G_ROM.local_ops.dt = dt
    return 0


# ============================================================
# 5) Core DD-NM-ROM
# ============================================================

class DDNMROM_VarSep:
    def __init__(self, part: DDPartition, manifold: VarSeparatedManifoldPack, local_ops: object):
        self.part = part
        self.mani = manifold

        self.mani_u_by_blk = None
        self.mani_v_by_blk = None
        self.mani_p_by_blk = None

        self.local_ops = local_ops
        self.Nd = part.Nd

        self._Jg_u_by_i: List[Dict[int, np.ndarray]] = [dict() for _ in range(self.Nd)]
        self._Jg_v_by_i: List[Dict[int, np.ndarray]] = [dict() for _ in range(self.Nd)]
        self._Jg_p_by_i: List[Dict[int, np.ndarray]] = [dict() for _ in range(self.Nd)]

        self._mp_dt_dirty = False
        self._mp_dt_last: Optional[float] = None

        self.r_u, self.r_v, self.r_p = manifold.r_u, manifold.r_v, manifold.r_p
        # self.r_blk = self.r_u + self.r_v + self.r_p
        # self.rtot = self.Nd * self.r_blk
        # self.blk_slices = [(b * self.r_blk, (b + 1) * self.r_blk) for b in range(self.Nd)]

        self.ru_by_blk = np.full(self.Nd, int(self.r_u), dtype=np.int32)
        self.rv_by_blk = np.full(self.Nd, int(self.r_v), dtype=np.int32)
        self.rp_by_blk = np.full(self.Nd, int(self.r_p), dtype=np.int32)
        self.rblk_by_blk = (self.ru_by_blk + self.rv_by_blk + self.rp_by_blk).astype(np.int32)

        self.off_blk = np.zeros(self.Nd, dtype=np.int64)
        if self.Nd > 1:
            self.off_blk[1:] = np.cumsum(self.rblk_by_blk[:-1], dtype=np.int64)
        self.off_u = self.off_blk.copy()
        self.off_v = (self.off_blk + self.ru_by_blk).astype(np.int64)
        self.off_p = (self.off_blk + self.ru_by_blk + self.rv_by_blk).astype(np.int64)

        self.rtot = int(self.off_blk[-1] + self.rblk_by_blk[-1]) if self.Nd > 0 else 0
        self.blk_slices = [(int(self.off_blk[j]), int(self.off_blk[j] + self.rblk_by_blk[j])) for j in range(self.Nd)]

        self.rtot_max = int(self.rtot)
        self.rtot_min = int(self.rtot)
        if getattr(self.mani, "kclus_models", None):
            km = self.mani.kclus_models
            ru_max = max(int(P.shape[1]) for P in km["u"]["Phis"])
            rv_max = max(int(P.shape[1]) for P in km["v"]["Phis"])
            rp_max = max(int(P.shape[1]) for P in km["p"]["Phis"])

            ru_min = min(int(P.shape[1]) for P in km["u"]["Phis"])
            rv_min = min(int(P.shape[1]) for P in km["v"]["Phis"])
            rp_min = min(int(P.shape[1]) for P in km["p"]["Phis"])
            self.rtot_max = int(self.Nd * (ru_max + rv_max + rp_max))
            self.rtot_min = int(self.Nd * (ru_min + rv_min + rp_min))

    @staticmethod
    def _mp_create_shm(shape, dtype):
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        shm = shared_memory.SharedMemory(create=True, size=nbytes)
        arr = np.ndarray(shape, dtype=np.dtype(dtype), buffer=shm.buf)
        return shm, arr

    def mp_setup(self, n_jobs: int, ctx_method: str = "fork", threadpool=None):
        if getattr(self, "_mp_pool", None) is not None:
            if int(getattr(self, "_mp_n_jobs", -1)) != int(n_jobs):
                self.mp_close()
            else:
                return

        ctx = mp.get_context(ctx_method)
        self._mp_n_jobs = int(n_jobs)

        self._shm: Dict[str, shared_memory.SharedMemory] = {}
        self._shm_arr: Dict[str, np.ndarray] = {}

        lo = self.local_ops
        if lo.un is None or lo.vn is None or lo.fx is None or lo.fy is None or lo.dt is None:
            raise RuntimeError("[DDNMROM_VarSep.mp_setup] local_ops.set_state(...) must be called before mp_setup().")

        self._shm["un"], self._shm_arr["un"] = self._mp_create_shm(lo.un.shape, lo.un.dtype)
        self._shm["vn"], self._shm_arr["vn"] = self._mp_create_shm(lo.vn.shape, lo.vn.dtype)
        self._shm["fx"], self._shm_arr["fx"] = self._mp_create_shm(lo.fx.shape, lo.fx.dtype)
        self._shm["fy"], self._shm_arr["fy"] = self._mp_create_shm(lo.fy.shape, lo.fy.dtype)

        self._shm["dt"], self._shm_arr["dt"] = self._mp_create_shm((1,), np.float64)
        # self._shm["ahat"], self._shm_arr["ahat"] = self._mp_create_shm((self.rtot,), np.float64)
        self._shm["rtot_cur"], self._shm_arr["rtot_cur"] = self._mp_create_shm((1,), np.int64)
        self._shm["ahat"], self._shm_arr["ahat"] = self._mp_create_shm((int(self.rtot_max),), np.float64)

        self._shm_arr["un"][...] = lo.un
        self._shm_arr["vn"][...] = lo.vn
        self._shm_arr["fx"][...] = lo.fx
        self._shm_arr["fy"][...] = lo.fy
        self._shm_arr["dt"][0] = float(lo.dt)
        self._shm_arr["rtot_cur"][0] = np.int64(int(self.rtot))

        self._mp_dt_last = float(lo.dt)
        self._mp_dt_dirty = False

        shm_meta = {k: {"name": self._shm[k].name, "shape": self._shm_arr[k].shape, "dtype": str(self._shm_arr[k].dtype)}
                    for k in self._shm.keys()}

        self._mp_pool = ctx.Pool(
            processes=self._mp_n_jobs,
            initializer=_mp_init_worker,
            initargs=(self, shm_meta, threadpool),
        )

    def mp_close(self):
        pool = getattr(self, "_mp_pool", None)
        if pool is not None:
            pool.close()
            pool.join()
            self._mp_pool = None

        if getattr(self, "_shm", None) is not None:
            for shm in self._shm.values():
                try:
                    shm.close()
                except Exception:
                    pass
            for shm in self._shm.values():
                try:
                    shm.unlink()
                except Exception:
                    pass
            self._shm = None
            self._shm_arr = None

    def mp_update_timestep_state(self):
        lo = self.local_ops
        self._shm_arr["un"][...] = lo.un
        self._shm_arr["vn"][...] = lo.vn
        self._shm_arr["fx"][...] = lo.fx
        self._shm_arr["fy"][...] = lo.fy

        dt_now = float(lo.dt)
        self._shm_arr["dt"][0] = dt_now
        if (self._mp_dt_last is None) or (dt_now != self._mp_dt_last):
            self._mp_dt_dirty = True

    def mp_update_ahat(self, ahat: np.ndarray):

        rcur = int(self.rtot)
        self._shm_arr["rtot_cur"][0] = rcur

        if ahat.dtype != self._shm_arr["ahat"].dtype:
            self._shm_arr["ahat"][:rcur] = ahat.astype(self._shm_arr["ahat"].dtype, copy=False)
        else:
            self._shm_arr["ahat"][:rcur] = ahat

    def _a_slices(self, j: int) -> Tuple[slice, slice, slice]:
        # base = j * self.r_blk
        # return (
        #     slice(base, base + self.r_u),
        #     slice(base + self.r_u, base + self.r_u + self.r_v),
        #     slice(base + self.r_u + self.r_v, base + self.r_blk),
        # )
        j = int(j)
        ru = int(self.ru_by_blk[j])
        rv = int(self.rv_by_blk[j])
        rp = int(self.rp_by_blk[j])
        ou = int(self.off_u[j])
        ov = int(self.off_v[j])
        op = int(self.off_p[j])
        return (slice(ou, ou + ru), slice(ov, ov + rv), slice(op, op + rp))

    def update_switching_pod_and_init_a(self, u_vec: np.ndarray, v_vec: np.ndarray, p_vec: np.ndarray) -> np.ndarray:

        kclus_models = self.mani.kclus_models
        # ksub_models = self.mani.ksub_models

        Nd = self.Nd
        part = self.part

        rows_by_sid = part.rows
        x_blocks_u = [u_vec[rows_by_sid[sid]] for sid in range(Nd)]
        x_blocks_v = [v_vec[rows_by_sid[sid]] for sid in range(Nd)]
        x_blocks_p = [p_vec[rows_by_sid[sid]] for sid in range(Nd)]

        mu_u_by_blk, Phi_u_by_blk, k_u_by_blk, a_u_by_blk = build_per_block_linear_models_from_kclus(
            part, kclus_models["u"]["mus_feat"], kclus_models["u"]["mu_next"], kclus_models["u"]["Phis"], x_blocks_u
        )
        mu_v_by_blk, Phi_v_by_blk, k_v_by_blk, a_v_by_blk = build_per_block_linear_models_from_kclus(
            part, kclus_models["v"]["mus_feat"], kclus_models["v"]["mu_next"], kclus_models["v"]["Phis"], x_blocks_v
        )
        mu_p_by_blk, Phi_p_by_blk, k_p_by_blk, a_p_by_blk = build_per_block_linear_models_from_kclus(
            part, kclus_models["p"]["mus_feat"], kclus_models["p"]["mu_next"], kclus_models["p"]["Phis"], x_blocks_p
        )
        # mu_u_by_blk, Phi_u_by_blk, k_u_by_blk, a_u_by_blk = build_per_block_linear_models_from_ksub(
        #     part, ksub_models["u"]["mus"], ksub_models["u"]["Phis"], x_blocks_u
        # )
        # mu_v_by_blk, Phi_v_by_blk, k_v_by_blk, a_v_by_blk = build_per_block_linear_models_from_ksub(
        #     part, ksub_models["v"]["mus"], ksub_models["v"]["Phis"], x_blocks_v
        # )
        # mu_p_by_blk, Phi_p_by_blk, k_p_by_blk, a_p_by_blk = build_per_block_linear_models_from_ksub(
        #     part, ksub_models["p"]["mus"], ksub_models["p"]["Phis"], x_blocks_p
        # )
        print(f"[update_switching_pod_and_init_a] k_u_by_blk={k_u_by_blk}")
        print(f"[update_switching_pod_and_init_a] k_v_by_blk={k_v_by_blk}")
        print(f"[update_switching_pod_and_init_a] k_p_by_blk={k_p_by_blk}")

        mani_u_by_blk = make_linear_manifold_with_dir_subnets_by_blk(part, mu_u_by_blk, Phi_u_by_blk)
        mani_v_by_blk = make_linear_manifold_with_dir_subnets_by_blk(part, mu_v_by_blk, Phi_v_by_blk)
        mani_p_by_blk = make_linear_manifold_with_dir_subnets_by_blk(part, mu_p_by_blk, Phi_p_by_blk)

        self.mani_u_by_blk = mani_u_by_blk
        self.mani_v_by_blk = mani_v_by_blk
        self.mani_p_by_blk = mani_p_by_blk

        # per-block reduced dims from selected Phi sizes
        if self.rtot_max != self.rtot_min:
            ru_new = np.empty(Nd, dtype=np.int32)
            rv_new = np.empty(Nd, dtype=np.int32)
            rp_new = np.empty(Nd, dtype=np.int32)
            for j in range(Nd):
                ru_new[j] = int(Phi_u_by_blk[j].shape[1])
                rv_new[j] = int(Phi_v_by_blk[j].shape[1])
                rp_new[j] = int(Phi_p_by_blk[j].shape[1])
            self.ru_by_blk = ru_new
            self.rv_by_blk = rv_new
            self.rp_by_blk = rp_new
            self.rblk_by_blk = (self.ru_by_blk + self.rv_by_blk + self.rp_by_blk).astype(np.int32)

            self.off_blk = np.zeros(Nd, dtype=np.int64)
            if Nd > 1:
                self.off_blk[1:] = np.cumsum(self.rblk_by_blk[:-1], dtype=np.int64)
            self.off_u = self.off_blk.copy()
            self.off_v = (self.off_blk + self.ru_by_blk).astype(np.int64)
            self.off_p = (self.off_blk + self.ru_by_blk + self.rv_by_blk).astype(np.int64)

            self.rtot = int(self.off_blk[-1] + self.rblk_by_blk[-1]) if Nd > 0 else 0
            self.blk_slices = [(int(self.off_blk[j]), int(self.off_blk[j] + self.rblk_by_blk[j])) for j in range(Nd)]

        a0 = np.zeros(self.rtot, dtype=float)
        for sid in range(Nd):
            s_u, s_v, s_p = self._a_slices(sid)
            a0[s_u] = a_u_by_blk[sid]
            a0[s_v] = a_v_by_blk[sid]
            a0[s_p] = a_p_by_blk[sid]

        return a0


    def reconstruct_z_i(self, i: int, ahat: np.ndarray, *, cache: bool = True) -> np.ndarray:
        m = self.part.maps[i]
        ns = int(m.S_i.size)
        u = np.zeros(ns)
        v = np.zeros(ns)
        p = np.zeros(ns)

        if cache:
            self._Jg_u_by_i[i].clear()
            self._Jg_v_by_i[i].clear()
            self._Jg_p_by_i[i].clear()

        dec_u = (self.mani_u_by_blk[i]["dec_jac_dir"] if self.mani_u_by_blk is not None else self.mani.u["dec_jac_dir"])
        dec_v = (self.mani_v_by_blk[i]["dec_jac_dir"] if self.mani_v_by_blk is not None else self.mani.v["dec_jac_dir"])
        dec_p = (self.mani_p_by_blk[i]["dec_jac_dir"] if self.mani_p_by_blk is not None else self.mani.p["dec_jac_dir"])

        for j0 in m.active_blks:
            j = int(j0)
            cols = m.cols_by_blk[j]
            d = m.pattern_by_blk[j]

            s_u, s_v, s_p = self._a_slices(j)

            u_sub, Jg_u = dec_u[d](ahat[s_u])
            v_sub, Jg_v = dec_v[d](ahat[s_v])
            p_sub, Jg_p = dec_p[d](ahat[s_p])

            u[cols] += u_sub
            v[cols] += v_sub
            p[cols] += p_sub

            if cache:
                self._Jg_u_by_i[i][j] = Jg_u
                self._Jg_v_by_i[i][j] = Jg_v
                self._Jg_p_by_i[i][j] = Jg_p

        return np.concatenate([u, v, p], axis=0)

    def local_reduced_system(self, i: int, ahat: np.ndarray):
        z_i = self.reconstruct_z_i(i, ahat, cache=True)
        r_i, J_i = self.local_ops.residual_jacobian(i, z_i)

        if not sp.isspmatrix_csc(J_i):
            J_i = J_i.tocsc()

        m = self.part.maps[i]
        ns = int(m.S_i.size)
        off_u, off_v, off_p = 0, ns, 2 * ns

        # ------------------------------------------------------------
        # Pressure mean penalty ingredients for owned rows of block i
        # ------------------------------------------------------------
        sid = int(i)
        cols_owned = m.cols_by_blk[i]

        # z_i has the structure [u_S, v_S, p_S].
        # off_p + cols_owned gives the pressure positions owned by block i within stencil S_i.
        p_owned = z_i[off_p + cols_owned]
        p_sum_owned = np.sum(p_owned)

        # Pressure decoder Jacobian already computed by reconstruct_z_i(..., cache=True).
        # This is d p_owned / d a_p_i.
        Jg_p_owned = self._Jg_p_by_i[i][i]

        if sp.issparse(Jg_p_owned):
            Cp_sum_owned = np.asarray(Jg_p_owned.sum(axis=0)).ravel()
        else:
            Cp_sum_owned = np.asarray(Jg_p_owned).sum(axis=0).ravel()
        # ------------------------------------------------------------

        active = m.active_blks
        nact = int(active.size)
        # ru, rv, rp = self.r_u, self.r_v, self.r_p
        # rblk = self.r_blk
        rblk_act = np.empty(nact, dtype=np.int32)
        ru_act   = np.empty(nact, dtype=np.int32)
        rv_act   = np.empty(nact, dtype=np.int32)
        rp_act   = np.empty(nact, dtype=np.int32)

        for a, j0 in enumerate(active):
            j = int(j0)
            ru_act[a] = int(self.ru_by_blk[j])
            rv_act[a] = int(self.rv_by_blk[j])
            rp_act[a] = int(self.rp_by_blk[j])
            rblk_act[a] = int(ru_act[a] + rv_act[a] + rp_act[a])

        loc_off = np.zeros(nact, dtype=np.int64)
        if nact > 1:
            loc_off[1:] = np.cumsum(rblk_act[:-1], dtype=np.int64)

        rloc = int(loc_off[-1] + rblk_act[-1]) if nact > 0 else 0

        Hloc = np.zeros((rloc, rloc))
        gloc = np.zeros(rloc)

        rows_by_a = [np.empty(0, dtype=int) for _ in range(nact)]
        Mu_by_a = [np.zeros((0, ru_act[a])) for a, _ in enumerate(active)]
        Mv_by_a = [np.zeros((0, rv_act[a])) for a, _ in enumerate(active)]
        Mp_by_a = [np.zeros((0, rp_act[a])) for a, _ in enumerate(active)]

        Jg_u_by_j = self._Jg_u_by_i[i]
        Jg_v_by_j = self._Jg_v_by_i[i]
        Jg_p_by_j = self._Jg_p_by_i[i]

        for a, j0 in enumerate(active):
            j = int(j0)
            cols = m.cols_by_blk[j]

            Jg_u = Jg_u_by_j[j]
            Jg_v = Jg_v_by_j[j]
            Jg_p = Jg_p_by_j[j]

            idx_u = off_u + cols
            idx_v = off_v + cols
            idx_p = off_p + cols
            idx_all = np.concatenate([idx_u, idx_v, idx_p])

            Jsub = J_i[:, idx_all].tocsr()
            rows_nz = np.flatnonzero(np.diff(Jsub.indptr) > 0)
            if rows_nz.size == 0:
                continue
            Jsubr = Jsub[rows_nz, :]

            nc = int(cols.size)
            Ju = Jsubr[:, 0:nc]
            Jv = Jsubr[:, nc:2 * nc]
            Jp = Jsubr[:, 2 * nc:3 * nc]

            Mu = Ju @ Jg_u
            Mv = Jv @ Jg_v
            Mp = Jp @ Jg_p

            rows_by_a[a] = rows_nz
            Mu_by_a[a] = Mu
            Mv_by_a[a] = Mv
            Mp_by_a[a] = Mp

            # base = a * rblk
            # su = slice(base, base + ru)
            # sv = slice(base + ru, base + ru + rv)
            # sp_ = slice(base + ru + rv, base + rblk)
            base = int(loc_off[a])
            ru = int(ru_act[a]); rv = int(rv_act[a]); rp = int(rp_act[a])
            su = slice(base, base + ru)
            sv = slice(base + ru, base + ru + rv)
            sp_ = slice(base + ru + rv, base + ru + rv + rp)

            r_nz = r_i[rows_nz]
            gloc[su] += Mu.T @ r_nz
            gloc[sv] += Mv.T @ r_nz
            gloc[sp_] += Mp.T @ r_nz

        for a in range(nact):
            rows_a = rows_by_a[a]
            if rows_a.size == 0:
                continue

            Mu_a, Mv_a, Mp_a = Mu_by_a[a], Mv_by_a[a], Mp_by_a[a]
            # base_a = a * rblk
            # su_a = slice(base_a, base_a + ru)
            # sv_a = slice(base_a + ru, base_a + ru + rv)
            # sp_a = slice(base_a + ru + rv, base_a + rblk)
            base_a = int(loc_off[a])
            rua = int(ru_act[a]); rva = int(rv_act[a]); rpa = int(rp_act[a])
            su_a = slice(base_a, base_a + rua)
            sv_a = slice(base_a + rua, base_a + rua + rva)
            sp_a = slice(base_a + rua + rva, base_a + rua + rva + rpa)

            for b in range(a, nact):
                rows_b = rows_by_a[b]
                if rows_b.size == 0:
                    continue

                inter, ia, ib = np.intersect1d(rows_a, rows_b, assume_unique=True, return_indices=True)
                if inter.size == 0:
                    continue

                Mu_b, Mv_b, Mp_b = Mu_by_a[b], Mv_by_a[b], Mp_by_a[b]
                # base_b = b * rblk
                # su_b = slice(base_b, base_b + ru)
                # sv_b = slice(base_b + ru, base_b + ru + rv)
                # sp_b = slice(base_b + ru + rv, base_b + rblk)
                base_b = int(loc_off[b])
                rub = int(ru_act[b]); rvb = int(rv_act[b]); rpb = int(rp_act[b])
                su_b = slice(base_b, base_b + rub)
                sv_b = slice(base_b + rub, base_b + rub + rvb)
                sp_b = slice(base_b + rub + rvb, base_b + rub + rvb + rpb)

                Muj = Mu_a[ia, :]
                Mvj = Mv_a[ia, :]
                Mpj = Mp_a[ia, :]
                Muk = Mu_b[ib, :]
                Mvk = Mv_b[ib, :]
                Mpk = Mp_b[ib, :]

                Huu = Muj.T @ Muk; Huv = Muj.T @ Mvk; Hup = Muj.T @ Mpk
                Hvu = Mvj.T @ Muk; Hvv = Mvj.T @ Mvk; Hvp = Mvj.T @ Mpk
                Hpu = Mpj.T @ Muk; Hpv = Mpj.T @ Mvk; Hpp = Mpj.T @ Mpk

                Hloc[su_a, su_b] += Huu; Hloc[su_a, sv_b] += Huv; Hloc[su_a, sp_b] += Hup
                Hloc[sv_a, su_b] += Hvu; Hloc[sv_a, sv_b] += Hvv; Hloc[sv_a, sp_b] += Hvp
                Hloc[sp_a, su_b] += Hpu; Hloc[sp_a, sv_b] += Hpv; Hloc[sp_a, sp_b] += Hpp

                if b != a:
                    Hloc[su_b, su_a] += Huu.T; Hloc[sv_b, su_a] += Huv.T; Hloc[sp_b, su_a] += Hup.T
                    Hloc[su_b, sv_a] += Hvu.T; Hloc[sv_b, sv_a] += Hvv.T; Hloc[sp_b, sv_a] += Hvp.T
                    Hloc[su_b, sp_a] += Hpu.T; Hloc[sv_b, sp_a] += Hpv.T; Hloc[sp_b, sp_a] += Hpp.T

        return sid, active, Hloc, gloc, np.sum(np.square(r_i)), p_sum_owned, Cp_sum_owned

    def assemble_global_system(self, ahat: np.ndarray, backend: Optional[str] = None, threads: Optional[int] = None,
                               threadpool: Optional[int] = None, chunksize: Optional[int] = None, sparse: bool = True,
                               pmean_penalty: float = 0.0, pmean_target: float = 0.0,
                               cholmod_lower: bool = False,):
        if cholmod_lower and not sparse:
            raise ValueError("cholmod_lower requires sparse=True")

        if backend is None:
            results = [self.local_reduced_system(i, ahat) for i in range(self.Nd)]
        elif backend == "threading":
            with threadpool_limits(limits=threadpool):
                if threads is None or int(threads) == 1:
                    results = [self.local_reduced_system(i, ahat) for i in range(self.Nd)]
                else:
                    results = Parallel(n_jobs=int(threads), backend="threading")(
                        delayed(self.local_reduced_system)(i, ahat) for i in range(self.Nd)
                    )
        elif backend == "mp_shm":
            if threads is None:
                raise ValueError("backend='mp_shm' requires threads.")
            if int(threads) > 1:
                self.mp_setup(n_jobs=int(threads), ctx_method="fork", threadpool=threadpool)
                self.mp_update_ahat(ahat)

                if getattr(self, "_mp_dt_dirty", False):
                    self._mp_pool.map(_mp_worker_set_dt, range(self._mp_n_jobs), chunksize=1)
                    self._mp_dt_dirty = False
                    self._mp_dt_last = float(self._shm_arr["dt"][0])

                results = self._mp_pool.map(_mp_worker_local_reduced_system, range(self.Nd), chunksize=chunksize)
            else:
                with threadpool_limits(limits=threadpool):
                    results = [self.local_reduced_system(i, ahat) for i in range(self.Nd)]
        else:
            raise ValueError(f"Unsupported backend={backend}")

        # rblk = self.r_blk
        rtot = self.rtot
        norm2_r = 0

        #-----------------------------------------------------------
        # Pressure mean penalty ingredients for global system assembly
        #-----------------------------------------------------------
        p_sum_by_blk = np.zeros(self.Nd, dtype=float)
        Cp_sum_by_blk = [None for _ in range(self.Nd)]
        seen_pmean_blk = np.zeros(self.Nd, dtype=bool)
        #-----------------------------------------------------------

        if sparse:
            g = np.zeros(rtot)
            blocks: Dict[Tuple[int, int], np.ndarray] = {}

            for (sid, active, Hloc, gloc, norm2_r_loc, p_sum_owned, Cp_sum_owned) in results:
                #-----------------------------------------------------------
                # Pressure mean penalty ingredients for global system assembly
                #-----------------------------------------------------------
                if seen_pmean_blk[sid]:
                    raise RuntimeError(
                        f"Duplicate pressure-mean contribution detected for block {sid}."
                    )

                Cp_sum_owned = np.asarray(Cp_sum_owned).ravel()
                expected_rp = int(self.rp_by_blk[sid])

                if Cp_sum_owned.size != expected_rp:
                    raise ValueError(
                        f"Invalid Cp_sum_owned size for block {sid}: "
                        f"got {Cp_sum_owned.size}, expected {expected_rp}."
                    )

                seen_pmean_blk[sid] = True
                p_sum_by_blk[sid] = p_sum_owned
                Cp_sum_by_blk[sid] = Cp_sum_owned
                #-----------------------------------------------------------

                nact = int(active.size)
                norm2_r += norm2_r_loc

                # local prefix-sum offsets for this active set
                rblk_act = np.array([int(self.rblk_by_blk[int(j)]) for j in active], dtype=np.int64)
                loc_off = np.zeros(nact, dtype=np.int64)
                if nact > 1:
                    loc_off[1:] = np.cumsum(rblk_act[:-1], dtype=np.int64)

                for a in range(nact):
                    ja = int(active[a])
                    # gs_a = slice(ja * rblk, ja * rblk + rblk)
                    # ls_a = slice(a * rblk, a * rblk + rblk)
                    ra0 = int(self.off_blk[ja])
                    rA  = int(self.rblk_by_blk[ja])
                    gs_a = slice(ra0, ra0 + rA)
                    ls0 = int(loc_off[a])
                    ls_a = slice(ls0, ls0 + rA)

                    g[gs_a] += gloc[ls_a]

                for a in range(nact):
                    ja = int(active[a])
                    # la0 = a * rblk
                    ra0 = int(self.off_blk[ja])
                    rA  = int(self.rblk_by_blk[ja])
                    la0 = int(loc_off[a])
                    for b in range(a, nact):
                        jb = int(active[b])
                        # lb0 = b * rblk
                        rb0 = int(self.off_blk[jb])
                        rB  = int(self.rblk_by_blk[jb])
                        lb0 = int(loc_off[b])

                        # Hij = Hloc[la0:la0 + rblk, lb0:lb0 + rblk]
                        Hij = Hloc[la0:la0 + rA, lb0:lb0 + rB]

                        if cholmod_lower:
                            if ja == jb:
                                key = (ja, ja)
                                value = Hij
                            elif ja > jb:
                                key = (ja, jb)
                                value = Hij
                            else:
                                key = (jb, ja)
                                value = Hij.T

                            if key in blocks:
                                blocks[key] += value
                            else:
                                blocks[key] = value.copy()
                        else:
                            key_ab = (ja, jb)
                            if key_ab in blocks:
                                blocks[key_ab] += Hij
                            else:
                                blocks[key_ab] = Hij.copy()

                            if b != a:
                                key_ba = (jb, ja)
                                HijT = Hij.T
                                if key_ba in blocks:
                                    blocks[key_ba] += HijT
                                else:
                                    blocks[key_ba] = HijT.copy()

            I_list, J_list, V_list = [], [], []
            # rr_base = np.arange(rblk, dtype=np.int64)
            # cc_base = np.arange(rblk, dtype=np.int64)

            for (ja, jb), Bij in blocks.items():
                # ra0 = ja * rblk
                # rb0 = jb * rblk

                # I = np.repeat(ra0 + rr_base, rblk)
                # J = np.tile(rb0 + cc_base, rblk)
                ra0 = int(self.off_blk[ja])
                rb0 = int(self.off_blk[jb])
                rA  = int(self.rblk_by_blk[ja])
                rB  = int(self.rblk_by_blk[jb])

                if cholmod_lower and ja == jb:
                    rr, cc = np.tril_indices(rA)
                    I = ra0 + rr
                    J = rb0 + cc
                    values = np.asarray(Bij)[rr, cc]
                else:
                    rr = np.arange(rA, dtype=np.int64)
                    cc = np.arange(rB, dtype=np.int64)
                    I = np.repeat(ra0 + rr, rB)
                    J = np.tile(rb0 + cc, rA)
                    values = np.asarray(Bij).ravel()

                I_list.append(I); J_list.append(J); V_list.append(values)

            if not cholmod_lower:
                I = np.concatenate(I_list) if I_list else np.array([], dtype=np.int64)
                J = np.concatenate(J_list) if J_list else np.array([], dtype=np.int64)
                V = np.concatenate(V_list) if V_list else np.array([], dtype=float)

                H = sp.coo_matrix((V, (I, J)), shape=(rtot, rtot)).tocsc()
        else:
            H = np.zeros((rtot, rtot))
            g = np.zeros(rtot)

            for (sid, active, Hloc, gloc, norm2_r_loc, p_sum_owned, Cp_sum_owned) in results:
                #-----------------------------------------------------------
                # Pressure mean penalty ingredients for global system assembly
                #-----------------------------------------------------------
                if seen_pmean_blk[sid]:
                    raise RuntimeError(
                        f"Duplicate pressure-mean contribution detected for block {sid}."
                    )

                Cp_sum_owned = np.asarray(Cp_sum_owned).ravel()
                expected_rp = int(self.rp_by_blk[sid])

                if Cp_sum_owned.size != expected_rp:
                    raise ValueError(
                        f"Invalid Cp_sum_owned size for block {sid}: "
                        f"got {Cp_sum_owned.size}, expected {expected_rp}."
                    )

                seen_pmean_blk[sid] = True
                p_sum_by_blk[sid] = p_sum_owned
                Cp_sum_by_blk[sid] = Cp_sum_owned
                #-----------------------------------------------------------

                nact = int(active.size)
                norm2_r += norm2_r_loc

                rblk_act = np.array([int(self.rblk_by_blk[int(j)]) for j in active], dtype=np.int64)
                loc_off = np.zeros(nact, dtype=np.int64)
                if nact > 1:
                    loc_off[1:] = np.cumsum(rblk_act[:-1], dtype=np.int64)

                for a in range(nact):
                    ja = int(active[a])
                    # gs_a = slice(ja * rblk, ja * rblk + rblk)
                    # ls_a = slice(a * rblk, a * rblk + rblk)
                    ra0 = int(self.off_blk[ja])
                    rA  = int(self.rblk_by_blk[ja])
                    la0 = int(loc_off[a])

                    gs_a = slice(ra0, ra0 + rA)
                    ls_a = slice(la0, la0 + rA)

                    g[gs_a] += gloc[ls_a]

                    for b in range(a, nact):
                        jb = int(active[b])
                        # gs_b = slice(jb * rblk, jb * rblk + rblk)
                        # ls_b = slice(b * rblk, b * rblk + rblk)
                        rb0 = int(self.off_blk[jb])
                        rB  = int(self.rblk_by_blk[jb])
                        lb0 = int(loc_off[b])

                        gs_b = slice(rb0, rb0 + rB)
                        ls_b = slice(lb0, lb0 + rB)

                        Hij = Hloc[ls_a, ls_b]
                        H[gs_a, gs_b] += Hij
                        if b != a:
                            H[gs_b, gs_a] += Hij.T

        # ------------------------------------------------------------
        # Pressure mean penalty ingredients: Add weak global pressure-mean penalty
        # ------------------------------------------------------------
        if not np.all(seen_pmean_blk):
            missing = np.where(~seen_pmean_blk)[0]
            raise RuntimeError(f"Missing pressure-mean contributions for blocks {missing.tolist()}.")

        N = self.part.N
        pmean = np.sum(p_sum_by_blk) / N - pmean_target

        beta = 0.0
        Cp_norm = 0.0

        if pmean_penalty > 0.0:
            pidx_list = []
            Cp_list = []

            for j in range(self.Nd):
                _, _, s_p = self._a_slices(j)

                pidx_j = np.arange(s_p.start, s_p.stop, dtype=np.int64)
                Cp_j = np.asarray(Cp_sum_by_blk[j]).ravel() / N

                pidx_list.append(pidx_j)
                Cp_list.append(Cp_j)

            pidx = np.concatenate(pidx_list)
            Cp = np.concatenate(Cp_list)

            Cp_norm = np.linalg.norm(Cp)

            # Recommended scaling:
            # penalty term = 0.5 * gamma * N * mean(p)^2
            beta = pmean_penalty * N

            # g_p <- g_p + beta * pmean * Cp
            g[pidx] += beta * pmean * Cp

            # H_pp <- H_pp + beta * Cp^T Cp
            if sparse:
                if cholmod_lower:
                    pressure_rows, pressure_cols = np.tril_indices(pidx.size)
                    I_list.append(pidx[pressure_rows])
                    J_list.append(pidx[pressure_cols])
                    V_list.append(
                        beta * (Cp[pressure_rows] * Cp[pressure_cols])
                    )
                else:
                    # Do not modify CSC/CSR entries by fancy indexing.
                    # Build a sparse rank-one correction instead.
                    Csp = sp.csr_matrix((Cp,(np.zeros(pidx.size, dtype=np.int64),pidx,),),shape=(1, self.rtot),)
                    H = H + beta * (Csp.T @ Csp)
            else:
                H[np.ix_(pidx, pidx)] += beta * np.outer(Cp, Cp)

        if sparse and cholmod_lower:
            I = np.concatenate(I_list) if I_list else np.array([], dtype=np.int64)
            J = np.concatenate(J_list) if J_list else np.array([], dtype=np.int64)
            V = np.concatenate(V_list) if V_list else np.array([], dtype=float)
            H = sp.coo_matrix((V, (I, J)), shape=(rtot, rtot)).tocsc()
            
        aux = {"pmean": pmean,"pmean_beta": beta,"Cp_norm": Cp_norm,}
        #------------------------------------------------------------

        return H, g, np.sqrt(norm2_r), aux

    def reconstruct_unique_fields(self, ahat: np.ndarray, nx: int, ny: int):
        N = int(nx * ny)
        u = np.zeros(N); v = np.zeros(N); p = np.zeros(N)

        for j in range(self.Nd):
            rows_j = self.part.rows[j]
            s_u, s_v, s_p = self._a_slices(j)
            u[rows_j] = self.mani_u_by_blk[j]["dec"](ahat[s_u]) if self.mani_u_by_blk is not None else self.mani.u["dec"](ahat[s_u])
            v[rows_j] = self.mani_v_by_blk[j]["dec"](ahat[s_v]) if self.mani_v_by_blk is not None else self.mani.v["dec"](ahat[s_v])
            p[rows_j] = self.mani_p_by_blk[j]["dec"](ahat[s_p]) if self.mani_p_by_blk is not None else self.mani.p["dec"](ahat[s_p])

        return u.reshape(nx, ny, order="C"), v.reshape(nx, ny, order="C"), p.reshape(nx, ny, order="C")
 
    def newton_solve(self, a0: np.ndarray, rel_r_tol: float, tol_g: float, tol_da: float, max_iter: int,
                     solver: str = "dense", linesearch: bool = False,
                     backend: Optional[str] = None, threads: Optional[int] = None,
                     threadpool: Optional[int] = None, chunksize: Optional[int] = None,
                     return_history: bool = True, verbose: bool = True,
                     pmean_penalty: float = 0.0, pmean_target: float = 0.0,
                     cholmod_solver: Optional[_FixedPatternCholmodSolver] = None,) -> Tuple[np.ndarray, dict]:
        a = a0.copy()
        hist = []
        pmean_hist = [] 
        info = {"converged": False, "iters": max_iter, "hist": hist, "pmean_hist": pmean_hist,}

        # ★ Initialize timing accumulators.
        assemble_time = 0.0
        solve_time = 0.0
        linesearch_time = 0.0

        prev_norm_r = None

        if solver == 'dense':
            sparse=False
        elif solver == 'sparse' or solver == 'spsolve':
            sparse=True
            if solver == 'sparse' and cholmod_solver is None:
                cholmod_solver = _FixedPatternCholmodSolver()
        elif solver == 'cg' or solver == 'pcg':
            sparse=True
            # --- CG settings (tune here) ---
            cg_tol = 1e-2 #1e-4
            cg_maxiter = 150 #500

            # Pick one:
            # precond_kind = "jacobi"
            # precond_kind = "ilu"
            precond_kind = "block_jacobi" #TODO: Need to parallelize

            # For block_jacobi:
            # r_blk = self.r_blk

            block_shift = 0.0   # set small value if some diagonal blocks are numerically ill-conditioned
            reg_eps = 0.0       # global regularization if needed (usually 0 if SPD)
        
        for it in range(1, max_iter+1):
            t0 = time.perf_counter()
            H, g, norm_r, aux = self.assemble_global_system(a, backend=backend, threads=threads, threadpool=threadpool, chunksize=chunksize,sparse=sparse,
                                                       pmean_penalty=pmean_penalty,pmean_target=pmean_target,
                                                       cholmod_lower=(solver == "sparse"),)
            assemble_time += time.perf_counter() - t0

            if prev_norm_r is None:
                rel_dec_r = None
            else:
                rel_dec_r = (prev_norm_r - norm_r) / prev_norm_r

            pmean = float(aux["pmean"])
            pmean_beta = float(aux["pmean_beta"])
            
            if solver == 'dense':
                t0 = time.perf_counter()
                sol = np.linalg.solve(H, -g)
                solve_time += time.perf_counter() - t0
            elif solver == 'sparse': 
                t0 = time.perf_counter()
                assert cholmod_solver is not None
                sol = cholmod_solver.solve(H, -g)
                solve_time += time.perf_counter() - t0
            elif solver == 'spsolve': 
                t0 = time.perf_counter()
                sol = sp.linalg.spsolve(H, -g)
                solve_time += time.perf_counter() - t0
            elif solver == 'cg':
                t0 = time.perf_counter()
                # Count CG iterations
                cg_its = {"k": 0}
                def _cb(_xk):
                    cg_its["k"] += 1
                if reg_eps != 0.0:
                    H = H + reg_eps * sp.eye(H.shape[0])
                Hcsr=H.tocsr()
                try:
                    sol, cg_info = sp.linalg.cg(Hcsr, -g, rtol=cg_tol, atol=0.0,
                                        maxiter=cg_maxiter, callback=_cb)
                except TypeError:
                    sol, cg_info = sp.linalg.cg(Hcsr, -g, tol=cg_tol,
                                        maxiter=cg_maxiter, callback=_cb)
                if cg_info != 0:
                    print(f"[{solver}] WARNING: {solver} not fully converged (info={cg_info}), it={it}, cg_iters={cg_its['k']}")
                # print(f"[Newton {it:02d}] {solver} iters = {cg_its['k']}, cg_info = {cg_info}")
                solve_time += time.perf_counter() - t0
            elif solver == 'pcg':
                t0 = time.perf_counter()
                cg_its = {"k": 0}
                def _cb(_xk):
                    cg_its["k"] += 1
                if reg_eps != 0.0:
                    H = H + reg_eps * sp.eye(H.shape[0])
                # Preconditioner (includes block_jacobi)
                blk_slices = self.blk_slices
                # fallback (single-process precond)
                M, _ = _build_preconditioner(
                    H,
                    kind=precond_kind,ilu_drop_tol=1e-4,
                    ilu_fill_factor=10.0,
                    blk_slices=blk_slices, 
                    block_shift=block_shift)
                Hcsr=H.tocsr()
                # SciPy version compatibility: newer uses rtol/atol, older uses tol
                try:
                    sol, cg_info = sp.linalg.cg(Hcsr, -g, rtol=cg_tol, atol=0.0,
                                        maxiter=cg_maxiter, M=M, callback=_cb)
                except TypeError:
                    sol, cg_info = sp.linalg.cg(Hcsr, -g, tol=cg_tol,
                                        maxiter=cg_maxiter, M=M, callback=_cb)
                if cg_info != 0:
                    print(f"[{solver}] WARNING: {solver} not fully converged (info={cg_info}), it={it}, cg_iters={cg_its['k']}")
                # print(f"[Newton {it:02d}] {solver} iters = {cg_its['k']}, cg_info = {cg_info}")
                solve_time += time.perf_counter() - t0

            da = sol[:self.rtot]

            if linesearch:
                cost_old = 0.5 * float(norm_r) ** 2
                if pmean_penalty > 0.0:
                    cost_old += 0.5 * pmean_beta * pmean ** 2

                alpha = 1.0
                accepted = False

                for _ in range(10):
                    a_trial = a + alpha * da

                    t0 = time.perf_counter()
                    Ht, gt, norm_r_t, aux_t = self.assemble_global_system(
                        a_trial,
                        backend=backend,
                        threads=threads,
                        threadpool=threadpool,
                        chunksize=chunksize,
                        sparse=sparse,
                        pmean_penalty=pmean_penalty,
                        pmean_target=pmean_target,
                        cholmod_lower=(solver == "sparse"),
                    )
                    linesearch_time += time.perf_counter() - t0

                    pmean_t = float(aux_t["pmean"])
                    pmean_beta_t = float(aux_t["pmean_beta"])

                    cost_new = 0.5 * float(norm_r_t) ** 2
                    if pmean_penalty > 0.0:
                        cost_new += 0.5 * pmean_beta_t * pmean_t ** 2

                    if cost_new <= cost_old * (1 - 1e-4 * alpha):
                        a = a_trial
                        accepted = True
                        break

                    alpha *= 0.5

                if not accepted:
                    a = a + 1e-2 * da
            else:
                a = a + da

            ng = float(np.linalg.norm(g))
            ns = float(np.linalg.norm(da))
            hist.append((ng, ns))
            pmean_hist.append(pmean)

            if verbose:
                if solver == "cg" or solver == "pcg":
                    msg = (
                        f"[DDROM] {solver}, Newton iter {it}: "
                        f"||r_prev|| = {norm_r:.3e}, "
                        f"||g|| = {ng:.3e}, "
                        f"||dw|| = {ns:.3e}, "
                        f"{solver}_its = {cg_its['k']}"
                    )
                else:
                    msg = (
                        f"[DDROM] {solver}, Newton iter {it}: "
                        f"||r_prev|| = {norm_r:.3e}, "
                        f"||g|| = {ng:.3e}, "
                        f"||dw|| = {ns:.3e}"
                    )

                if pmean_penalty > 0.0:
                    msg += f", mean(p) = {pmean:.3e}"

                if rel_dec_r is not None:
                    msg += f", rel_dec_r = {rel_dec_r:.3e}"

                print(msg)

            r_rel_converged = (rel_dec_r is not None and np.abs(rel_dec_r) <= rel_r_tol)
            if ng < tol_g or ns < tol_da or r_rel_converged:
                info["converged"] = True
                info["iters"] = it
                info["reason"] = (
                    "rel_dec_r" if r_rel_converged
                    else "tol_g" if ng < tol_g
                    else "tol_da")
                info["rel_dec_r"] = rel_dec_r
                break
            prev_norm_r = norm_r

        # ★ Store timing results in info.
        info["time_assemble"] = assemble_time
        info["time_solve"] = solve_time
        info["time_linesearch"] = linesearch_time

        if not return_history:
            info.pop("hist", None)
        else:
            info["hist"] = hist
            info["pmean_hist"] = pmean_hist 

        return a, info
           

# ============================================================
# 6) Runner (kept in core)
# ============================================================

def run_dd_nm_rom(
    nx: int, ny: int, Lx: float, Ly: float, nt: int, dt: float, nu: float,
    tau: float,
    nsub_x: int, nsub_y: int, part: DDPartition,
    Dx: sp.csr_matrix, Dy: sp.csr_matrix, A: sp.csr_matrix, Lap: sp.csr_matrix,
    forcing_fun: Optional[Callable] = None,
    forcing_kwargs: Optional[dict] = None,
    manifold: VarSeparatedManifoldPack = None,  # type: ignore
    solver: str = "dense",
    linesearch: bool = False,
    backend: Optional[str] = None,
    threads: Optional[int] = None,
    threadpool: Optional[int] = None,
    save_every: int = 1,
    pmean_penalty: float = 0.0,
    pmean_target: float = 0.0,
):

    forcing_kwargs = {} if forcing_kwargs is None else dict(forcing_kwargs)

    tauLap = None if float(tau) == 0.0 else (float(tau) * Lap)

    local_ops = NSLocalOpsAdapter(part, Dx, Dy, A, build_local_residual_and_jac, tauLap)
    rom = DDNMROM_VarSep(part, manifold, local_ops)

    if solver == "sparse" and getattr(manifold, "kclus_models", None):
        raise ValueError(
            "solver='sparse' supports only a fixed POD rank or fixed AE "
            "latent space; switching POD is not supported"
        )

    u = np.zeros((nx, ny), dtype=float)
    v = np.zeros((nx, ny), dtype=float)
    p = np.zeros((nx, ny), dtype=float)

    a = np.zeros(rom.rtot, dtype=float)

    u0_vec = u.ravel(order="C")
    v0_vec = v.ravel(order="C")
    p0_vec = p.ravel(order="C")

    if manifold.kclus_models:
        a = rom.update_switching_pod_and_init_a(u0_vec, v0_vec, p0_vec)
    else:
        for j in range(rom.Nd):
            rows_j = rom.part.rows[j]
            s_u, s_v, s_p = rom._a_slices(j)
            a[s_u] = rom.mani.u["enc"](u0_vec[rows_j])
            a[s_v] = rom.mani.v["enc"](v0_vec[rows_j])
            a[s_p] = rom.mani.p["enc"](p0_vec[rows_j])

    X, Y = np.meshgrid(np.linspace(0, Lx, nx), np.linspace(0, Ly, ny), indexing="ij")
    vel_out: List[np.ndarray] = []
    pres_out: List[np.ndarray] = []
    saved_steps = [] 

    total_assemble_time = 0.0
    total_solve_time = 0.0
    total_linesearch_time = 0.0
    total_newton_iters = 0

    if backend == "mp_shm" and threads is not None and int(threads) > 1:
        if forcing_fun is None:
            fx = np.zeros_like(u); fy = np.zeros_like(v)
        else:
            F = forcing_fun(float(dt), X, Y, **forcing_kwargs)
            fx = F[..., 0]
            fy = F[..., 1]
        local_ops.set_state(u, v, fx, fy, float(dt))
        chunksize = max(1, rom.Nd // int(threads))
        rom.mp_setup(n_jobs=int(threads), ctx_method="fork", threadpool=threadpool)
    else:
        chunksize = None

    cholmod_solver = (
        _FixedPatternCholmodSolver() if solver == "sparse" else None
    )

    for k in range(1, int(nt) + 1):
        t = float(k) * float(dt)
        if forcing_fun is None:
            fx = np.zeros_like(u); fy = np.zeros_like(v)
        else:
            F = forcing_fun(t, X, Y, **forcing_kwargs)
            fx = F[..., 0]
            fy = F[..., 1]

        local_ops.set_state(u, v, fx, fy, float(dt))

        if backend == "mp_shm" and threads is not None and int(threads) > 1:
            rom.mp_update_timestep_state()

        a, info = rom.newton_solve(
            a, rel_r_tol=1e-3, tol_g=1e-8, tol_da=1e-9, max_iter=7,
            solver=solver, linesearch=linesearch,
            backend=backend, threads=threads, threadpool=threadpool, chunksize=chunksize,
            return_history=True, verbose=True,
            pmean_penalty=pmean_penalty, pmean_target=pmean_target,
            cholmod_solver=cholmod_solver,
        )
        # rel_r_tol=1e-3, tol_g=1e-8, tol_da=1e-9, max_iter=7

        if info["converged"]:
            print(f"[DD-NM-ROM] ({solver}, linesearch:{linesearch}, parallel:{backend}, n_threads:{threads}, pool:{threadpool}) "
                  f"step {k}: Newton converged in {info['iters']} iters")
        else:
            print(f"[DD-NM-ROM] ({solver}, linesearch:{linesearch}, parallel:{backend}, n_threads:{threads}, pool:{threadpool}) "
                  f"step {k}: Newton did not converge (iters={info['iters']})")
            # for ng, ns in info['hist']:
            #     print(f"ng: {ng:.2e}, ns: {ns:.2e}")

        total_assemble_time += float(info["time_assemble"])
        total_solve_time += float(info["time_solve"])
        total_linesearch_time += float(info["time_linesearch"])
        total_newton_iters += int(info["iters"])

        u, v, p = rom.reconstruct_unique_fields(a, nx, ny)
        if rom.mani.kclus_models:
            a = rom.update_switching_pod_and_init_a(u.flatten(), v.flatten(), p.flatten())
        
        if (k-1) % save_every == 0:
            vel_out.append(np.stack([u, v], axis=-1))
            pres_out.append(p)
            saved_steps.append(k) 

    if backend == "mp_shm" and threads is not None and int(threads) > 1:
        rom.mp_close()

    total_core_time = total_assemble_time + total_solve_time + total_linesearch_time
    print("======== DD-NM-ROM timing summary ========")
    print(f"Number of subdomains (Nd)      : {rom.Nd}  ({nsub_x} x {nsub_y})")
    print(f"Reduced dim per block (r_blk)  : {np.mean(rom.rblk_by_blk)}")
    print(f"Global reduced dim (rtot)      : {rom.rtot}")
    print(f"Total assemble time             : {total_assemble_time:.6f} s")
    print(f"Total solve time                : {total_solve_time:.6f} s")
    print(f"Total linesearch time           : {total_linesearch_time:.6f} s")
    print(f"Total assemble+solve+LS time    : {total_core_time:.6f} s")
    print(f"Total Newton iterations         : {total_newton_iters}")

    print("---- Averages per Newton iteration ----")
    print(f"Average assemble time per iter        : {total_assemble_time / total_newton_iters:.6e} s")
    print(f"Average solve time per iter           : {total_solve_time / total_newton_iters:.6e} s")
    print(f"Average linesearch time per iter      : {total_linesearch_time / total_newton_iters:.6e} s")
    print(f"Average assemble+solve+LS time per iter: {total_core_time / total_newton_iters:.6e} s")

    print(f"---- Averages per time step (nt={nt}) ----")
    print(f"Average assemble time per step        : {total_assemble_time / nt:.6e} s")
    print(f"Average solve time per step           : {total_solve_time / nt:.6e} s")
    print(f"Average linesearch time per step      : {total_linesearch_time / nt:.6e} s")
    print(f"Average assemble+solve+LS time per step: {total_core_time / nt:.6e} s")

    if cholmod_solver is not None:
        print("---- CHOLMOD fixed-pattern breakdown ----")
        print(f"Preparation time                 : {cholmod_solver.preparation_seconds:.6f} s")
        print(f"Symbolic analysis time           : {cholmod_solver.analysis_seconds:.6f} s")
        print(f"Numerical factorization time     : {cholmod_solver.factorization_seconds:.6f} s")
        print(f"Substitution time                : {cholmod_solver.substitution_seconds:.6f} s")
        print(f"Symbolic analysis count          : {cholmod_solver.analysis_count}")
        print(f"Numerical factorization count    : {cholmod_solver.factorization_count}")
        print(f"Substitution count               : {cholmod_solver.solve_count}")
    print("=======================================")

    time_breakdown = {
        "assemble": total_assemble_time,
        "solve": total_solve_time,
        "linesearch": total_linesearch_time,
    }
    if cholmod_solver is not None:
        time_breakdown.update({
            "cholmod_preparation": cholmod_solver.preparation_seconds,
            "cholmod_analysis": cholmod_solver.analysis_seconds,
            "cholmod_factorization": cholmod_solver.factorization_seconds,
            "cholmod_substitution": cholmod_solver.substitution_seconds,
            "cholmod_analysis_count": cholmod_solver.analysis_count,
            "cholmod_factorization_count": cholmod_solver.factorization_count,
            "cholmod_solve_count": cholmod_solver.solve_count,
        })

    return vel_out, pres_out, saved_steps, total_newton_iters, time_breakdown

def run_ddrom_case(
    *,
    angles_deg = None,   # (9,) degrees
    sparsity = None,     # (nsub,) 0/1 or bool
    jitter = None,       # (nsub,2) (dx,dy) per sid
    forces = None,
    out_dir: str,
    config: dict,
    manifold=None,  # VarSeparatedManifoldPack
) -> dict:
    """
    DD-ROM case runner.
    - time integration: run_dd_nm_rom (user-defined core)
    - post processing: same pack/save/divergence/summary/animation steps as the FOM
    """

    # ---------------------------
    # (A) config unpack (FOM style)
    # ---------------------------
    nx     = int(config["nx"])
    ny     = int(config["ny"])
    Lx     = float(config["Lx"])
    Ly     = float(config["Ly"])
    nt     = int(config["nt"])
    dt     = float(config["dt"])
    nu     = float(config["nu"])
    tau    = float(config.get("tau", 0.0))

    nsub_x = int(config["nsub_x"])
    nsub_y = int(config["nsub_y"])

    save_every = int(config.get("save_every", 1))

    # solver knobs (pass-through)
    solver     = str(config.get("solver", "dense"))
    linesearch = bool(config.get("linesearch", False))
    backend    = config.get("backend", None)
    threads    = config.get("threads", None)
    threadpool = config.get("threadpool", None)

    # forcing options (same as the FOM)
    center_box = config.get("center_box", ((0.4, 0.6), (0.4, 0.6)))
    smooth     = config.get("smooth", ("gaussian", 0.06))  # None / ("cosine", w) / ("gaussian", sigma)
    # center_box =  config.get("center_box", ((0.0, 1.0), (0.0, 1.0)))
    # smooth = config.get("smooth", ("sin2", 0.0))
    apply_time_decay = config.get("apply_time_decay", True)

    # pressure mean penalty (weak enforcement of mean(p) = pmean_target)
    pmean_penalty = float(config.get("pmean_penalty", 0.0))
    pmean_target = float(config.get("pmean_target", 0.0))

    # ---------------------------
    # (B) operators & partition
    # ---------------------------
    Dx, Dy, Lap = build_2d_fd_operators(nx, ny, Lx, Ly)
    A = build_I_dt_minus_nu_Lap(Lap, dt, nu)
    part = DDPartition(nx, ny, nsub_x, nsub_y)

    # if angles_deg.shape != (nsub_x * nsub_y,):
    #     raise ValueError(f"angles_deg must be shape ({nsub_x * nsub_y,},), got {angles_deg.shape}")
    # if sparsity.shape != (nsub_x * nsub_y,):
    #     raise ValueError(f"sparsity must be shape ({nsub_x * nsub_y,},), got {sparsity.shape}")
    # if jitter.shape != (nsub_x * nsub_y, 2):
    #     raise ValueError(f"jitter must be shape ({nsub_x * nsub_y,}, 2), got {jitter.shape}")
    
    dir_by_sid = array_to_by_sid(angles_deg, nsub_x, nsub_y, cast=float) if angles_deg is not None else None
    sparsity_by_sid = array_to_by_sid(sparsity, nsub_x, nsub_y, cast=bool) if sparsity is not None else None
    jitter_by_sid = array_to_by_sid(jitter, nsub_x, nsub_y)  if jitter is not None else None
    forces_by_sid = array_to_by_sid(forces, nsub_x, nsub_y)  if forces is not None else None

    forcing_fun = forcing_function_grid
    forcing_kwargs = dict(
        dir_by_sid=dir_by_sid,
        nsub_x=nsub_x,
        nsub_y=nsub_y,
        center_box=center_box,
        smooth=smooth,
        sparsity_by_sid=sparsity_by_sid,
        jitter_by_sid=jitter_by_sid,
        forces_by_sid=forces_by_sid,
        apply_time_decay=apply_time_decay,
    )

    # ---------------------------
    # (D) run DD-NM-ROM (core)
    # ---------------------------
    t0 = time.perf_counter()
    vel_list, pres_list, saved_steps, total_newton_iters, time_breakdown = run_dd_nm_rom(
        nx=nx, ny=ny, Lx=Lx, Ly=Ly, nt=nt, dt=dt, nu=nu,
        tau=tau,
        nsub_x=nsub_x, nsub_y=nsub_y, part=part,
        Dx=Dx, Dy=Dy, A=A, Lap=Lap,
        forcing_fun=forcing_fun,
        forcing_kwargs=forcing_kwargs,
        manifold=manifold,
        solver=solver,
        linesearch=linesearch,
        backend=backend,
        threads=threads,
        threadpool=threadpool,
        save_every=save_every,
        pmean_penalty=pmean_penalty,
        pmean_target=pmean_target,
        )
    t1 = time.perf_counter()
    wall_s = float(t1 - t0)

    # ---- pack & save npz (save u,v,p for each case) ----
    # vel_list: list of (nx,ny,2)
    # pres_list: list of (nx,ny)
    vel = np.asarray(vel_list)            # (Ns, nx, ny, 2)
    pres = np.asarray(pres_list)          # (Ns, nx, ny)
    steps = np.asarray(saved_steps)       # (Ns,)

    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(out_dir, "snapshots.npz"),
        velocity=vel,
        pressure=pres,
        saved_steps=steps,
        angles_deg=np.asarray(angles_deg) if angles_deg is not None else np.array([]),
        sparsity=np.asarray(sparsity) if sparsity is not None else np.array([]),
        jitter=np.asarray(jitter) if jitter is not None else np.array([]),
        forces=np.asarray(forces) if forces is not None else np.array([]),
        nx=np.int32(nx), ny=np.int32(ny),
        Lx=np.float64(Lx), Ly=np.float64(Ly),
        nt=np.int32(nt), dt=np.float64(dt), nu=np.float64(nu),
        tau=np.float64(tau),
        save_every=np.int32(save_every),
        nsub_x=np.int32(nsub_x), nsub_y=np.int32(nsub_y),
        center_box=np.asarray(center_box, dtype=float),
        smooth=np.asarray(smooth, dtype=object),
    )

    # compute divergence of velocity field
    div_l2_list = []
    div_linf_list = []

    for v_ in vel_list:
        divu = divergence(v_[..., 0], v_[..., 1], dx=Lx/(nx-1), dy=Ly/(ny-1))
        div_l2_list.append(np.linalg.norm(divu) / np.sqrt(divu.size))
        div_linf_list.append(np.max(np.abs(divu)))

    div_l2_arr = np.array(div_l2_list, float)
    div_linf_arr = np.array(div_linf_list, float)

    # ---- return a small summary (JSON) ----
    summary = {
        "status": "ok",
        "wall_s": wall_s,
        "time_breakdown": {
            "assemble": time_breakdown["assemble"],
            "solve": time_breakdown["solve"],
            "linesearch": time_breakdown["linesearch"],
        },
        "total_newton_iters": total_newton_iters,
        "num_snaps": int(vel.shape[0]),
        "save_every": save_every,
        "nt": nt,
        "nx": nx,
        "ny": ny,
        "dt": dt,
        "nu": nu,
        "tau": tau,
        "u_max": float(np.max(np.abs(vel[..., 0]))),
        "v_max": float(np.max(np.abs(vel[..., 1]))),
        "p_mean": float(np.mean(pres)),
        "div_l2_mean": float(div_l2_arr.mean()),
        "div_l2_max":  float(div_l2_arr.max()),
        "div_linf_max": float(div_linf_arr.max()),
        "pmean_penalty": pmean_penalty,
        "pmean_target": pmean_target
    }

    cholmod_keys = (
        "cholmod_preparation",
        "cholmod_analysis",
        "cholmod_factorization",
        "cholmod_substitution",
        "cholmod_analysis_count",
        "cholmod_factorization_count",
        "cholmod_solve_count",
    )
    for key in cholmod_keys:
        if key in time_breakdown:
            summary["time_breakdown"][key] = time_breakdown[key]

    if bool(config.get("make_animation", False)):
        # Construct X,Y,dx,dy consistently for saving and plotting.
        x = np.linspace(0, Lx, nx)
        y = np.linspace(0, Ly, ny)
        X, Y = np.meshgrid(x, y, indexing="ij")

        dx = Lx / (nx - 1)
        dy = Ly / (ny - 1)

        # save_animation(
        #     X=X, Y=Y,
        #     vel_saved=vel,         # (Ns,nx,ny,2) saved velocity
        #     saved_steps=steps,     # (Ns,) original timestep indices of saved snapshots
        #     dt=dt, Lx=Lx, Ly=Ly,
        #     dx=dx, dy=dy,
        #     out_path=os.path.join(out_dir, "animation.mp4"),
        # )

        # save_pressure_animation(
        #     X=X, Y=Y,
        #     p_saved=pres,
        #     saved_steps=steps,
        #     dt=dt, Lx=Lx, Ly=Ly,
        #     out_path=os.path.join(out_dir, "pressure_animation.mp4"),
        #     levels=100,
        #     cmap="coolwarm",     # diverging cmap
        #     p_percentile=100.0,  # default: full range
        #     cbar_label="Pressure",
        # )

        save_uvpw_animation(
            X=X, Y=Y,
            vel_saved=vel,
            p_saved=pres,
            saved_steps=steps,
            dt=dt, Lx=Lx, Ly=Ly,
            dx=dx, dy=dy,
            out_path=os.path.join(out_dir, "uvpw_animation.mp4"))

    return summary
