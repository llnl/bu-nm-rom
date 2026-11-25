# ddrom/train/train_ae.py

import os
import re
import json
import time
import pickle
import argparse
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.utils.prune as prune
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, TensorDataset

from sklearn.neighbors import NearestNeighbors
import warnings

warnings.filterwarnings("ignore", message=".*Sparse CSR tensor support is in beta state.*")

# -----------------------------
# Utils
# -----------------------------
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def write_json(path: str, obj: Dict[str, Any]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def torch_load_checkpoint(path: str, map_location: torch.device) -> Dict[str, Any]:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)

def parse_case_id(case_dir: str) -> Optional[int]:
    m = re.search(r"case_(\d{6})$", case_dir)
    return int(m.group(1)) if m else None

def find_duplicates(values: List[int]) -> List[int]:
    seen = set()
    dup = []
    for value in values:
        if value in seen and value not in dup:
            dup.append(value)
        seen.add(value)
    return dup

def list_case_dirs(
    results_root: str,
    split: str,
    case_start: Optional[int],
    case_end: Optional[int],
    case_ids: Optional[List[int]] = None,
) -> List[str]:
    if case_ids is not None and (case_start is not None or case_end is not None):
        raise ValueError("case_ids cannot be used with case_start or case_end")

    split_dir = os.path.join(results_root, split)
    if not os.path.isdir(split_dir):
        if case_ids is not None:
            raise RuntimeError(f"Split directory not found for requested case ids: {split_dir}")
        return []
    all_dirs = []
    for name in os.listdir(split_dir):
        if name.startswith("case_"):
            d = os.path.join(split_dir, name)
            if os.path.isdir(d):
                all_dirs.append(d)
    all_dirs.sort(key=lambda d: parse_case_id(d) if parse_case_id(d) is not None else 10**18)

    if case_ids is not None:
        dup = find_duplicates(case_ids)
        if dup:
            raise ValueError(f"Duplicate case ids for split '{split}': {dup}")
        case_map = {}
        for d in all_dirs:
            cid = parse_case_id(d)
            if cid is not None:
                case_map[cid] = d
        missing = [cid for cid in case_ids if cid not in case_map]
        if missing:
            raise RuntimeError(f"Requested case ids not found in split '{split}': {missing}")
        return [case_map[cid] for cid in case_ids]

    if case_start is None and case_end is None:
        return all_dirs

    out = []
    for d in all_dirs:
        cid = parse_case_id(d)
        if cid is None:
            continue
        if case_start is not None and cid < case_start:
            continue
        if case_end is not None and cid >= case_end:
            continue
        out.append(d)
    return out

def validate_case_selector(
    name: str,
    case_start: Optional[int],
    case_end: Optional[int],
    case_ids: Optional[List[int]],
) -> None:
    if case_ids is not None and (case_start is not None or case_end is not None):
        raise ValueError(f"--{name}_case_ids cannot be used with --{name}_case_start or --{name}_case_end")

def format_case_selector(
    case_start: Optional[int],
    case_end: Optional[int],
    case_ids: Optional[List[int]],
) -> str:
    if case_ids is not None:
        return f"ids {case_ids}"
    return f"range {case_start}..{case_end}"

def case_selector_tag(
    prefix: str,
    case_start: Optional[int],
    case_end: Optional[int],
    case_ids: Optional[List[int]],
) -> str:
    if case_ids is not None:
        return f"{prefix}ids{len(case_ids)}"
    start_tag = case_start if case_start is not None else "all"
    end_tag = (case_end - 1) if case_end is not None else "all"
    return f"{prefix}{start_tag}-{end_tag}"


# -----------------------------
# Grid / Partition (uniform)
# -----------------------------
@dataclass(frozen=True)
class GridConfig:
    nx: int
    ny: int
    nsub_x: int
    nsub_y: int

def build_rows_by_sid(cfg: GridConfig) -> List[np.ndarray]:
    bx_edges = np.linspace(0, cfg.nx, cfg.nsub_x + 1, dtype=int)
    by_edges = np.linspace(0, cfg.ny, cfg.nsub_y + 1, dtype=int)
    rows: List[np.ndarray] = []
    for bx in range(cfg.nsub_x):
        for by in range(cfg.nsub_y):
            i0, i1 = bx_edges[bx], bx_edges[bx + 1]
            j0, j1 = by_edges[by], by_edges[by + 1]
            ii, jj = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), indexing="ij")
            idx = (ii * cfg.ny + jj).ravel(order="C").astype(np.int64)
            rows.append(idx)
    return rows

def load_case_npz(case_dir: str) -> Tuple[GridConfig, np.ndarray, np.ndarray]:
    npz_path = os.path.join(case_dir, "snapshots.npz")
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Missing snapshots.npz in {case_dir}")
    npz = np.load(npz_path, allow_pickle=False)

    vel = np.asarray(npz["velocity"])   # (T,nx,ny,2)
    pres = np.asarray(npz["pressure"])  # (T,nx,ny)

    cfg = GridConfig(
        nx=int(npz["nx"]),
        ny=int(npz["ny"]),
        nsub_x=int(npz["nsub_x"]),
        nsub_y=int(npz["nsub_y"]),
    )

    # sanity
    if vel.ndim != 4 or vel.shape[-1] != 2:
        raise ValueError(f"velocity must be (T,nx,ny,2); got {vel.shape}")
    if pres.ndim != 3:
        raise ValueError(f"pressure must be (T,nx,ny); got {pres.shape}")
    if vel.shape[1] != cfg.nx or vel.shape[2] != cfg.ny:
        raise ValueError("velocity shape inconsistent with nx,ny")
    if pres.shape[1] != cfg.nx or pres.shape[2] != cfg.ny:
        raise ValueError("pressure shape inconsistent with nx,ny")

    return cfg, vel, pres


# -----------------------------
# Build X in memory
# -----------------------------
def collect_field_samples(case_dirs: List[str], field: str) -> Tuple[GridConfig, np.ndarray]:
    """
    Build samples for a single split (train or test) and a single field.

    Returns:
      cfg0
      X_all : (M, Nr) float32, where M = (#cases * #sids * T)
    """
    if not case_dirs:
        raise RuntimeError("No case_dirs provided.")

    cfg0, vel0, pres0 = load_case_npz(case_dirs[0])
    rows_by_sid = build_rows_by_sid(cfg0)
    nsub = len(rows_by_sid)
    T = int(vel0.shape[0])
    N = cfg0.nx * cfg0.ny
    Nr = int(rows_by_sid[0].size)

    # uniform block sanity
    for r in rows_by_sid:
        if r.size != Nr:
            raise ValueError("Non-uniform partition detected; expected uniform blocks.")

    X_list: List[np.ndarray] = []

    for cdir in case_dirs:
        cfg, vel, pres = load_case_npz(cdir)
        if cfg != cfg0:
            raise ValueError(f"GridConfig mismatch across cases. First={cfg0}, this={cfg} in {cdir}")
        if int(vel.shape[0]) != T:
            raise ValueError(f"T mismatch across cases. First T={T}, this T={vel.shape[0]} in {cdir}")

        if field == "u":
            flat = vel[..., 0].reshape(T, N).astype(np.float32, copy=False)
        elif field == "v":
            flat = vel[..., 1].reshape(T, N).astype(np.float32, copy=False)
        elif field == "p":
            flat = pres.reshape(T, N).astype(np.float32, copy=False)
        elif field == "uv":
            flat_u = vel[..., 0].reshape(T, N).astype(np.float32, copy=False)
            flat_v = vel[..., 1].reshape(T, N).astype(np.float32, copy=False)
            flat = np.concatenate([flat_u, flat_v], axis=0)  # (2T, N)
        else:
            raise ValueError(f"Unknown field={field}")

        # per sid: take rows => (T, Nr) or (2T, Nr)
        for rows in rows_by_sid:
            X_list.append(flat[:, rows])  # (T, Nr) or (2T, Nr)

    # stack over (case,sid): (case*sids*T, Nr) or (case*sids*2T, Nr)
    X_all = np.vstack(X_list).astype(np.float32, copy=False)
    return cfg0, X_all


# -----------------------------
# Train/Val split indices
# -----------------------------
def make_train_val_indices(N: int, train_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.arange(N)
    rng.shuffle(idx)
    n_train = int(train_ratio * N)
    train_idx = idx[:n_train]
    val_idx = idx[n_train:]
    return train_idx, val_idx


# -----------------------------
# Normalization
# -----------------------------
def compute_scale_offset(Xt: np.ndarray, mode: str = "per_dof", kind: str = "maxabs", eps: float = 1e-12,) -> Tuple[np.ndarray, np.ndarray]:
    
    Nr = Xt.shape[1]

    if mode == "none" or kind == "none":
        scale = np.ones(Nr, dtype=np.float32)
        offset = np.zeros(Nr, dtype=np.float32)
        return scale, offset
    if mode == "per_dof":
        x_min = Xt.min(axis=0)
        x_max = Xt.max(axis=0)
        x_mean = Xt.mean(axis=0)
        x_std = Xt.std(axis=0)
        x_absmax = np.max(np.abs(Xt), axis=0)
    elif mode == "global":
        g_min = Xt.min()
        g_max = Xt.max()
        g_mean = Xt.mean()
        g_std = Xt.std()
        g_absmax = np.max(np.abs(Xt))

        x_min = np.full(Nr, g_min, dtype=Xt.dtype)
        x_max = np.full(Nr, g_max, dtype=Xt.dtype)
        x_mean = np.full(Nr, g_mean, dtype=Xt.dtype)
        x_std = np.full(Nr, g_std, dtype=Xt.dtype)
        x_absmax = np.full(Nr, g_absmax, dtype=Xt.dtype)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    if kind == "standardize":
        scale = x_std.copy()
        scale[scale < eps] = 1.0
        offset = x_mean.copy()
    elif kind == "maxabs":
        scale = x_absmax.copy()
        scale[scale < eps] = 1.0
        offset = np.zeros(Nr, dtype=Xt.dtype)
    elif kind == "minmax11":
        scale = 0.5 * (x_max - x_min)
        scale[scale < eps] = 1.0
        offset = 0.5 * (x_max + x_min)
    elif kind == "minmax01":
        scale = x_max - x_min
        scale[scale < eps] = 1.0
        offset = x_min
    else:
        raise ValueError(f"Unknown kind: {kind}")

    return scale.astype(np.float32), offset.astype(np.float32)

# -----------------------------
# Mask creation
# -----------------------------
def _knn_adjacency(points: np.ndarray, k: int):
    n = len(points)
    nbrs = NearestNeighbors(n_neighbors=k, algorithm="auto").fit(points)
    idx = nbrs.kneighbors(points, return_distance=False)

    rows, cols = [], []
    for i in range(n):
        neigh = idx[i]
        rows.extend([i] * len(neigh))
        cols.extend(neigh)

    A = sp.coo_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(n, n)).tocsr()
    # A = A.minimum(A.T)
    return A

def create_mask_knn(b: int, db: int, points: np.ndarray, k: int, print_plot: bool = False):
    local = _knn_adjacency(points, k).astype("int8")
    m = local.shape[0]

    M2 = int(b + db * (m - 1))
    basis = np.zeros((m, M2), dtype="int8")

    block = np.ones(b, dtype="int8")
    ind = np.arange(b)
    for row in range(m):
        col = ind + row * db
        basis[row, col] = block

    col_ind = np.array([], dtype=np.int32)
    row_ind = np.array([], dtype=np.int32)
    for i in range(m):
        col = basis[sp.find(local[i])[1]].sum(axis=0).nonzero()[0]
        row = np.full(col.size, i, dtype=np.int32)
        col_ind = np.append(col_ind, col)
        row_ind = np.append(row_ind, row)

    mask = torch.zeros((m, M2), dtype=torch.bool)
    r = torch.from_numpy(row_ind).long()
    c = torch.from_numpy(col_ind).long()
    mask[r, c] = True
    connectivity = torch.stack((r, c), dim=0)

    if print_plot:
        print(f"Sparsity in {m} by {M2} mask: {(1.0-row_ind.size/(m*M2))*100:.2f}%")

        plt.figure()
        plt.spy(mask,marker='+',color='red', markersize=3,aspect='auto')
        plt.title("Sparse Connection Mask", fontsize=16, fontweight='bold')
        plt.xlabel("Input dimension", fontsize=12)
        plt.ylabel("Output dimension", fontsize=12)
        plt.grid(False)
        plt.tight_layout()
        plt.savefig(f"sparse_mask_b{b}_db{db}_k{k}.png", dpi=300, bbox_inches='tight') 
        plt.close()

    return mask, connectivity

def create_mask(out_shape=(40,40), patch_size=(2,2), patch_kernel_size=(3,3), patch_stride=(1,1)):
    """
    Creates mask and connectivity matrices based on the given shape and patch information.
    
    Args:
        out_shape (tuple): Output shape (oh, ow).
        patch_size (tuple): Patch size (ph, pw).
        patch_kernel_size (tuple): Patch kernel size (pkh, pkw).
        patch_stride (tuple): Patch stride size (skh, skw).
        
    Returns:
        tuple: A tuple containing the (mask, connectivity) matrices.
    """
    oh, ow = out_shape
    ph, pw = patch_size
    pkh, pkw = patch_kernel_size
    skh, skw = patch_stride

    kh = ph * pkh
    kw = pw * pkw
    sh = ph * skh
    sw = pw * skw

    ih = (oh - 1) * sh + kh
    iw = (ow - 1) * sw + kw

    in_features = ih * iw
    indices = torch.arange(in_features).view(1, 1, ih, iw).float()

    unfold = nn.Unfold(kernel_size=(kh, kw), stride=(sh, sw))
    unfolded_indices = unfold(indices).squeeze(0).long() 

    out_features = oh * ow
    mask = torch.zeros(out_features, in_features, dtype=torch.bool)

    for l in range(out_features):
        idx = unfolded_indices[:, l]
        mask[l, idx] = True

    r, c = torch.where(mask)
    connectivity = torch.stack((r, c), dim=0)
    
    return mask, connectivity
# ============================================================
# TODO: Geometry-aware anchor-based sparse mask
# ============================================================
#
# Goal
# ----
# Replace the current 1D index-based hidden block construction
#
#     basis[j, j*db : j*db + b] = 1
#
# with a geometry-aware global anchor point cloud.
#
# Key idea
# --------
# - Original points are physical mesh/cell points.
# - Anchor points are generated globally inside the spatial domain.
# - Anchor points are shared across nearby original points.
# - For each original point j, H(j) is defined by a radius query:
#
#       H(j) = { anchor a : ||anchor_points[a] - points[j]|| <= r_anchor }
#
# - The anchor generation should ensure:
#
#       len(H(j)) >= b_anchor   for every original point j
#
# - Therefore, total number of anchors M is NOT N*b.
#   Nearby points can share anchors because their r_anchor neighborhoods overlap.
#
#
# Inputs
# ------
# points      : (N, dim) original physical coordinates
# k_neighbor : number of original-point kNN neighbors for N(i)
# r_anchor   : radius used to define H(j)
# b_anchor   : minimum number of anchors required inside r_anchor for each point
#
#
# Outputs
# -------
# mask             : (N, M) boolean sparse mask
# connectivity     : (2, nnz) sparse connectivity indices
#
#
# Step 1. Generate global anchor point cloud
# ------------------------------------------
# Initialize anchor_points as an empty global/shared set.
#
# Repeat until every original point j has at least b anchors within r_anchor:
#
#     1. Compute current H(j) for all points:
#
#            H(j) = anchors within distance r_anchor from points[j]
#
#     2. Find deficient points:
#
#            deficient = { j : len(H(j)) < b_anchor }
#
#     3. For each deficient point j:
#
#            num_missing = b_anchor - len(H(j))
#
#            Generate candidate anchors inside the ball centered at points[j]
#            with radius r_anchor.
#
#            Add selected candidates to the global anchor_points set.
#
#            Important:
#              - These anchors are global, not owned exclusively by j.
#              - Nearby points may also include these anchors in their H(.)
#                if their r_anchor balls overlap.
#
#     4. Optional:
#
#            Avoid adding duplicate or nearly duplicate anchors.
#            For example, reject a candidate if it is closer than eps_merge
#            to an existing anchor.
#
# After this step:
#
#     anchor_points.shape = (M, dim)
#     M is determined by geometry and overlap, not by N*b.
#
#
# Step 2. Build radius-based anchor groups H(j)
# ---------------------------------------------
# Using the final anchor_points, perform a radius search:
#
#     For each original point j:
#
#         H_list[j] = all anchor indices a such that
#
#             ||anchor_points[a] - points[j]|| <= r_anchor
#
# Sanity check:
#
#     assert len(H_list[j]) >= b for all j
#
#
# Step 3. Build original-point kNN neighborhoods N(i)
# ---------------------------------------------------
# Build a kNN graph using original points only:
#
#     For each output/original point i:
#
#         N(i) = k nearest original points to points[i]
#
# Store:
#
#     neighbor_indices[i, :] = N(i)
#
# Note:
#     This kNN is defined on original physical points,
#     not on anchor points.
#
#
# Step 4. Build sparse mask rows
# ------------------------------
# For each output point i:
#
#     S_i = empty set
#
#     For each original neighbor j in N(i):
#
#         S_i = S_i union H_list[j]
#
#     For each anchor index a in S_i:
#
#         mask[i, a] = True
#
# Equivalently:
#
#     S(i) = union_{j in N(i)} H(j)
#
#
# Step 5. Convert to connectivity
# -------------------------------
# Initialize:
#
#     row_indices = []
#     col_indices = []
#
# For each output point i:
#
#     For each anchor a in S(i):
#
#         row_indices.append(i)
#         col_indices.append(a)
#
# Then:
#
#     r = torch.tensor(row_indices, dtype=torch.long)
#     c = torch.tensor(col_indices, dtype=torch.long)
#
#     connectivity = torch.stack([r, c], dim=0)
#
#     mask = torch.zeros((N, M), dtype=torch.bool)
#     mask[r, c] = True
#
#
# Mathematical definition
# -----------------------
# Original-point kNN neighborhood:
#
#     N(i) = kNN(points, points[i])
#
# Radius-based anchor group:
#
#     H(j) = { a : ||anchor_points[a] - points[j]|| <= r_anchor }
#
# Output support:
#
#     S(i) = union_{j in N(i)} H(j)
#
# Sparse mask:
#
#     mask[i, a] = True  iff  a in S(i)
def create_mask_old(m=1600, b=100, db=10, nx=40, ny=40):
    
    # local
    Mb=sp.diags([np.ones(nx),np.ones(nx),np.ones(nx)],[0,-1,1],(nx,nx))
    M=sp.kron(sp.eye(ny),Mb,format="csr")

    Ib=sp.eye(nx)
    N=sp.kron(sp.diags([np.ones(ny),np.ones(ny),np.ones(ny)],[0,-1,1],(ny,ny)),Ib,format="csr")

    local=(M+N).astype('int8')
    I,J,V=sp.find(local)
    local[I,J]=1

    # basis
    M2 = int(b + db*(m-1))
    basis = np.zeros((m,M2),dtype='int8')

    block = np.ones(b,dtype='int8')
    ind = np.arange(b)
    for row in range(m):
        col = ind + row*db
        basis[row,col] = block
    
    # mask
    col_ind=np.array([],dtype='int8')
    row_ind=np.array([],dtype='int8')
    for i in range(m):
        col=basis[sp.find(local[i])[1]].sum(axis=0).nonzero()[0]
        row=i*np.ones(col.size)

        col_ind=np.append(col_ind,col)
        row_ind=np.append(row_ind,row)

    data=np.ones(row_ind.size, dtype=bool)
    mask_np=sp.csr_matrix((data,(row_ind,col_ind)), shape=(m,M2), dtype=bool).toarray()

    # torch mask
    mask = torch.as_tensor(mask_np, dtype=torch.bool)
    # connectivity
    r, c = torch.where(mask)
    connectivity = torch.stack((r, c), dim=0)

    return mask, connectivity

def create_mask_1band(n_block=144, n_input=5300, n_output=1600):

    mask = torch.zeros((n_output, n_input), dtype=torch.bool)

    for i in range(n_output):
        s_i = round(i / (n_output - 1) * (n_input - n_block))
        e_i = s_i + n_block
        mask[i, s_i:e_i] = True

    r, c = torch.where(mask)

    connectivity = torch.stack((r, c), dim=0)

    return mask, connectivity

class SparseLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, connectivity=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        dummy_val = torch.ones(connectivity.shape[1])
        coo = torch.sparse_coo_tensor(connectivity, dummy_val, (out_features, in_features))
        csr = coo.to_sparse_csr()

        self.register_buffer("crow_indices", csr.crow_indices())
        self.register_buffer("col_indices", csr.col_indices())
        self.weight = nn.Parameter(torch.empty(connectivity.shape[1]))

        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        fan_in_per_row = self.crow_indices[1:] - self.crow_indices[:-1]
        fan_in_per_row = torch.clamp(fan_in_per_row.float(), min=1.0)
        bounds_per_row = 1.0 / torch.sqrt(fan_in_per_row)
        
        with torch.no_grad():
            row_indices = torch.arange(self.out_features, device=self.weight.device).repeat_interleave(
                self.crow_indices[1:] - self.crow_indices[:-1]
            )
            weight_bounds = bounds_per_row[row_indices]
            self.weight.data.uniform_(-1.0, 1.0).mul_(weight_bounds)

            if self.bias is not None:
                self.bias.data.uniform_(-1.0, 1.0).mul_(bounds_per_row)

    @property
    def sparse_weight(self):
        return torch.sparse_csr_tensor(
            self.crow_indices, 
            self.col_indices, 
            self.weight, 
            size=(self.out_features, self.in_features)
        )

    def forward(self, inputs):
        batch_shapes = inputs.shape[:-1]
        inputs_flat = inputs.reshape(-1, self.in_features)

        output_flat = torch.sparse.mm(self.sparse_weight, inputs_flat.t()).t()

        if self.bias is not None:
            output_flat += self.bias

        return output_flat.view(*batch_shapes, self.out_features)
    
# -----------------------------
# Model = Encoder/Decoder
# -----------------------------
class Encoder(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_sizes: List[int],
        latent_size: int,
        activation_fn,
        scale: torch.Tensor,
        ref: torch.Tensor,
        layer_type: str,
        device: torch.device,
        mask: Optional[torch.Tensor] = None,
        connectivity: Optional[torch.Tensor] = None,
        bias=False
    ):
        super().__init__()
        self.register_buffer("scale", scale)
        self.register_buffer("ref", ref)

        if layer_type not in ("dense", "prune", "sparse"):
            raise ValueError(f"Unsupported encoder layer_type={layer_type}")
        self.layer_type = layer_type

        layers = []
        in_dim = input_size
        for i, h_size in enumerate(hidden_sizes):
            if layer_type == "sparse" and i ==0:
                if connectivity is None:
                    raise ValueError("connectivity must be provided for encoder layer_type='sparse'")
                layers.append(SparseLinear(in_dim, h_size, bias=True, connectivity=connectivity))
            else:
                layers.append(nn.Linear(in_dim, h_size, bias=True))
            layers.append(activation_fn())
            in_dim = h_size
        layers.append(nn.Linear(in_dim, latent_size, bias=bias))
        self.encoder = nn.Sequential(*layers).to(device)

        # prune output layer if requested
        if self.layer_type == "prune":
            if mask is None:
                raise ValueError("mask must be provided for decoder layer_type='prune'")
            prune.custom_from_mask(self.encoder[0], name="weight", mask=mask.to(device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder((x - self.ref) / self.scale)


class Decoder(nn.Module):
    def __init__(
        self,
        latent_size: int,
        hidden_size: int,
        output_size: int,
        activation_fn,
        scale: torch.Tensor,
        ref: torch.Tensor,
        layer_type: str,
        device: torch.device,
        mask: Optional[torch.Tensor] = None,
        connectivity: Optional[torch.Tensor] = None,
        bias = False
    ):
        super().__init__()
        self.register_buffer("scale", scale)
        self.register_buffer("ref", ref)

        if layer_type not in ("dense", "prune", "sparse"):
            raise ValueError(f"Unsupported decoder layer_type={layer_type}")
        self.layer_type = layer_type

        if layer_type == "sparse":
            if connectivity is None:
                raise ValueError("connectivity must be provided for decoder layer_type='sparse'")
            self.decoder = nn.Sequential(
                nn.Linear(latent_size, hidden_size, bias=True),
                activation_fn(),
                SparseLinear(hidden_size, output_size, bias=bias, connectivity=connectivity),
            ).to(device)
        else:
            self.decoder = nn.Sequential(
                nn.Linear(latent_size, hidden_size, bias=True),
                activation_fn(),
                nn.Linear(hidden_size, output_size, bias=bias),
            ).to(device)

        # prune output layer if requested
        if self.layer_type == "prune":
            if mask is None:
                raise ValueError("mask must be provided for decoder layer_type='prune'")
            prune.custom_from_mask(self.decoder[-1], name="weight", mask=mask.to(device))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.scale * self.decoder(z) + self.ref

# -----------------------------
# Training + evaluation
# -----------------------------
@torch.no_grad()
def reconstruction_error_mean(enc: nn.Module, dec: nn.Module, loader: DataLoader, device: torch.device) -> float:
    enc.eval()
    dec.eval()
    errs = []
    for (xb,) in loader:
        xb = xb.to(device)
        z = enc(xb)
        xhat = dec(z)
        num = torch.norm(xhat - xb, dim=1)
        den = torch.norm(xb, dim=1) + 1e-12
        errs.append((num / den).detach().cpu())
    if not errs:
        return float("nan")
    return float(torch.cat(errs).mean().item())

def count_active_parameters(model: nn.Module) -> int:
    total_params = 0

    for module in model.modules():
        if isinstance(module, nn.Linear):
            if hasattr(module, "weight_mask") and module.weight_mask is not None:
                total_params += int(module.weight_mask.sum().item())
            else:
                total_params += module.weight.numel()

            if module.bias is not None:
                total_params += module.bias.numel()

        elif isinstance(module, SparseLinear):
            total_params += module.weight.numel()

            if module.bias is not None:
                total_params += module.bias.numel()

    return total_params

def train_one_field(
    *,
    field: str,
    X_train: np.ndarray,              # (Mtr, Nr)
    X_val: np.ndarray,                # (Mva, Nr)
    X_test: Optional[np.ndarray],     # (Mte, Nr) or None
    # X_train_all: np.ndarray,  # (Mtr, Nr)
    # X_test_all: Optional[np.ndarray],  # (Mte, Nr) or None
    cfg0: GridConfig,
    out_dir: str,
    model_tag: str,
    device: torch.device,
    # split/norm
    # train_ratio: float,
    # seed: int,
    norm_mode: str,
    norm_kind: str,
    norm_eps: float,
    # model/hparams
    latent_size: int,
    activation: str,
    bias: bool,
    en_layer_type: str,
    de_layer_type: str,
    en_hidden_sizes: List[int],
    mask_type: str,
    k: int,
    b: int,
    db: int,
    # training
    num_epochs: int,
    print_interval: int,
    lr: float,
    lr_patience: int,
    early_stop_patience: int,
    batch_size: int,
    resume_ckpt: bool,
    run_start_time: float,
    max_train_seconds: Optional[float],
) -> Dict[str, Any]:
  
    Mtr, Nr = X_train.shape
    Mva = X_val.shape[0]
    scale_np, offset_np = compute_scale_offset(X_train, mode = norm_mode, kind =norm_kind, eps=norm_eps)

    # points for mask (block grid -> Nr points)
    bx_nx = cfg0.nx // cfg0.nsub_x
    by_ny = cfg0.ny // cfg0.nsub_y
    xv, yv = np.meshgrid(np.linspace(0, 1, bx_nx), np.linspace(0, 1, by_ny), indexing="ij")
    points = np.vstack((xv.flatten(), yv.flatten())).T
    if points.shape[0] != Nr:
        raise ValueError(f"points size mismatch: got {points.shape[0]}, expected Nr={Nr}")

    # mask, connectivity = create_mask(b=b, db=db, points=points, k=k, print_plot=False)
    out_shape=(bx_nx, by_ny)
    patch_size=(b,b)
    patch_kernel_size=(k,k)
    patch_stride=(db,db)
    if mask_type == 'new':
        mask, connectivity = create_mask(out_shape=out_shape, patch_size=patch_size, patch_kernel_size=patch_kernel_size, patch_stride=patch_stride)
    elif mask_type == 'knn':
        mask, connectivity = create_mask_knn(b=b, db=db, points=points, k=k, print_plot=False)
    elif mask_type == 'old':
        mask, connectivity = create_mask_old(m=Nr, b=b, db=db, nx=bx_nx, ny=by_ny)
    elif mask_type == '1band':
        mask, connectivity = create_mask_1band(n_block=b, n_input=db, n_output=Nr)
    else:
        raise ValueError(f"Unsupported mask_type={mask_type}")

    act_map = {"silu": nn.SiLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh}
    if activation.lower() not in act_map:
        raise ValueError(f"Unsupported activation={activation}")
    activation_fn = act_map[activation.lower()]

    # hidden size for decoder (your formula)
    de_hidden_size = mask.shape[1]
    if en_layer_type == "prune" or en_layer_type == "sparse":
        en_hidden_sizes = [de_hidden_size]
        print("Encoder is sparse and symmetric with Decoder. en_hidden_size is ignored.")

    # torch buffers for scale/ref
    scale_t = torch.from_numpy(scale_np).to(device)
    ref_t = torch.from_numpy(offset_np).to(device)

    enc = Encoder(
        input_size=Nr,
        hidden_sizes=en_hidden_sizes,
        latent_size=latent_size,
        activation_fn=activation_fn,
        scale=scale_t,
        ref=ref_t,
        layer_type=en_layer_type,
        device=device,
        mask=mask.T if en_layer_type == "prune" else None,
        connectivity=connectivity.flip(0) if en_layer_type == "sparse" else None,
        bias=bias,
    )
    dec = Decoder(
        latent_size=latent_size,
        hidden_size=de_hidden_size,
        output_size=Nr,
        activation_fn=activation_fn,
        scale=scale_t,
        ref=ref_t,
        layer_type=de_layer_type,
        device=device,
        mask=mask if de_layer_type == "prune" else None,
        connectivity=connectivity if de_layer_type == "sparse" else None,
        bias=bias
    )

    enc_params = count_active_parameters(enc)
    dec_params = count_active_parameters(dec)
    total_params = enc_params + dec_params
    print(
        f"[AE {field}] Parameters: "
        f"enc_params={enc_params:,} "
        f"dec_params={dec_params:,} "
        f"total_params={total_params:,}"
    )

    # dataloaders (in-memory)
    Xtr = torch.from_numpy(X_train).float()
    Xva = torch.from_numpy(X_val).float()

    train_loader = DataLoader(TensorDataset(Xtr), batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(TensorDataset(Xva), batch_size=batch_size, shuffle=False, drop_last=False)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=lr)
    scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=lr_patience, min_lr=1e-6)
    ckpt_path = os.path.join(out_dir, f"{model_tag}.pth")
    ckpt_config = {
        "field": field,
        "nx": cfg0.nx, "ny": cfg0.ny,
        "nsub_x": cfg0.nsub_x, "nsub_y": cfg0.nsub_y,
        "Nr": Nr,
        "en_hidden_sizes": en_hidden_sizes,
        "latent_size": latent_size,
        "de_hidden_size": de_hidden_size,
        "activation": activation,
        "bias": bias,
        "en_layer_type": en_layer_type,
        "de_layer_type": de_layer_type,
        "k": k, "b": b, "db": db,
        "num_epochs": num_epochs,
        "print_interval": print_interval,
        "lr": lr,
        "lr_patience": lr_patience,
        "early_stop_patience": early_stop_patience,
        "batch_size": batch_size,
        "train_ratio": Mtr/(Mtr+Mva),
        "mask_type": mask_type,
    }

    train_loss_history: List[float] = []
    val_loss_history: List[float] = []
    lr_history: List[float] = []

    best_val_loss = float("inf")
    epochs_no_improve = 0
    best_enc_state = None
    best_dec_state = None
    start_epoch = 1
    completed_epoch = 0

    if resume_ckpt:
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"[AE {field}] --resume_ckpt requested, but checkpoint does not exist: {ckpt_path}")
        checkpoint = torch_load_checkpoint(ckpt_path, map_location=device)
        resume_state = checkpoint.get("resume_state")
        if resume_state is None:
            raise KeyError(f"[AE {field}] Checkpoint has no resume_state and cannot resume: {ckpt_path}")
        saved_config = checkpoint.get("config", {})
        structural_keys = [
            "field", "nx", "ny", "nsub_x", "nsub_y", "Nr",
            "en_hidden_sizes", "latent_size", "de_hidden_size",
            "activation", "bias", "en_layer_type", "de_layer_type",
            "k", "b", "db",
            "mask_type"
        ]
        mismatches = [
            key for key in structural_keys
            if saved_config.get(key) != ckpt_config.get(key)
        ]
        if mismatches:
            details = ", ".join(
                f"{key}: saved={saved_config.get(key)!r} current={ckpt_config.get(key)!r}"
                for key in mismatches
            )
            raise ValueError(f"[AE {field}] Checkpoint config mismatch for resume: {details}")

        enc.load_state_dict(resume_state["encoder_state_dict"])
        dec.load_state_dict(resume_state["decoder_state_dict"])
        optimizer.load_state_dict(resume_state["optimizer_state_dict"])
        scheduler.load_state_dict(resume_state["scheduler_state_dict"])

        train_loss_history = [float(v) for v in resume_state.get("train_loss_history", [])]
        val_loss_history = [float(v) for v in resume_state.get("val_loss_history", [])]
        lr_history = [float(v) for v in resume_state.get("lr_history", [])]
        best_val_loss = float(resume_state.get("best_val_loss", float("inf")))
        epochs_no_improve = int(resume_state.get("epochs_no_improve", 0))
        best_enc_state = resume_state.get("best_encoder_state_dict")
        best_dec_state = resume_state.get("best_decoder_state_dict")
        completed_epoch = int(resume_state.get("completed_epoch", 0))
        start_epoch = completed_epoch + 1
        print(f"[AE {field}] Resumed checkpoint -> {ckpt_path} (completed_epoch={completed_epoch})")

    time_limit_reached = False
    stop_reason = "num_epochs"

    t0 = time.time()
    for epoch in range(start_epoch, num_epochs + 1):
        epoch_t0 = time.time()
        # ---- train ----
        enc.train()
        dec.train()
        running = 0.0
        n_seen = 0

        for (xb,) in train_loader:
            xb = xb.to(device)
            z = enc(xb)
            xhat = dec(z)
            loss = criterion(xhat, xb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            bs = xb.shape[0]
            running += loss.item() * bs
            n_seen += bs

        train_loss_epoch = running / max(1, n_seen)

        # ---- val ----
        enc.eval()
        dec.eval()
        running = 0.0
        n_seen = 0
        with torch.no_grad():
            for (xb,) in val_loader:
                xb = xb.to(device)
                z = enc(xb)
                xhat = dec(z)
                loss = criterion(xhat, xb)
                bs = xb.shape[0]
                running += loss.item() * bs
                n_seen += bs
        val_loss_epoch = running / max(1, n_seen)

        train_loss_history.append(float(train_loss_epoch))
        val_loss_history.append(float(val_loss_epoch))

        scheduler.step(val_loss_epoch)
        current_lr = float(optimizer.param_groups[0]["lr"])
        lr_history.append(current_lr)
        completed_epoch = epoch

        improved = val_loss_epoch < best_val_loss
        if improved:
            best_val_loss = val_loss_epoch
            epochs_no_improve = 0
            best_enc_state = {k: v.detach().clone() for k, v in enc.state_dict().items()}
            best_dec_state = {k: v.detach().clone() for k, v in dec.state_dict().items()}
        else:
            epochs_no_improve += 1

        if (epoch == 1) or (epoch % print_interval == 0):
            print(
                f"[AE {field}] Epoch {epoch:05d}/{num_epochs} "
                f"train={train_loss_epoch:.6e} val={val_loss_epoch:.6e} "
                f"best={best_val_loss:.6e} no_improve={epochs_no_improve} lr={current_lr:.2e}"
            )

        if epochs_no_improve >= early_stop_patience:
            print(f"[AE {field}] Early stopping at epoch {epoch} (no improvement for {epochs_no_improve} epochs).")
            stop_reason = "early_stop"
            break

        if max_train_seconds is not None:
            epoch_wall_s = time.time() - epoch_t0
            elapsed_total_s = time.time() - run_start_time
            remaining_s = max_train_seconds - elapsed_total_s
            if remaining_s <= epoch_wall_s:
                print(
                    f"[AE {field}] Time limit reached after epoch {epoch}. "
                    f"elapsed={elapsed_total_s:.2f}s remaining={remaining_s:.2f}s "
                    f"last_epoch={epoch_wall_s:.2f}s"
                )
                time_limit_reached = True
                stop_reason = "time_limit"
                break

    t1 = time.time()
    print(f"[AE {field}] Total training time: {t1-t0:.2f} seconds")

    latest_enc_state = {k: v.detach().clone() for k, v in enc.state_dict().items()}
    latest_dec_state = {k: v.detach().clone() for k, v in dec.state_dict().items()}
    if best_enc_state is None or best_dec_state is None:
        best_enc_state = latest_enc_state
        best_dec_state = latest_dec_state

    # load best
    if best_enc_state is not None and best_dec_state is not None:
        enc.load_state_dict(best_enc_state)
        dec.load_state_dict(best_dec_state)

    torch.save(
        {
            "encoder_state_dict": enc.state_dict(),
            "decoder_state_dict": dec.state_dict(),
            "config": ckpt_config,
            "history": {
                "train_loss": train_loss_history,
                "val_loss": val_loss_history,
                "lr": lr_history,
            },
            "norm": {
                "scale": scale_np,
                "offset": offset_np,
                "norm_mode": norm_mode,
                "norm_kind": norm_kind
            },
            "timing": {
                "train_wall_s": t1 - t0,
                "completed_epoch": completed_epoch,
                "stop_reason": stop_reason,
            },
            "resume_state": {
                "encoder_state_dict": latest_enc_state,
                "decoder_state_dict": latest_dec_state,
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "completed_epoch": completed_epoch,
                "best_val_loss": float(best_val_loss),
                "epochs_no_improve": int(epochs_no_improve),
                "best_encoder_state_dict": best_enc_state,
                "best_decoder_state_dict": best_dec_state,
                "train_loss_history": train_loss_history,
                "val_loss_history": val_loss_history,
                "lr_history": lr_history,
                "stop_reason": stop_reason,
            },
        },
        ckpt_path,
    )
    print(f"[AE {field}] Saved torch checkpoint -> {ckpt_path}")

    history_curve_path = ckpt_path.replace(".pth", ".png")

    _, ax1 = plt.subplots(figsize=(6,4))
    epochs_axis = range(1, len(train_loss_history) + 1)
    ax1.plot(epochs_axis, train_loss_history, label="train loss", linewidth=1.5)
    ax1.plot(epochs_axis, val_loss_history, label="val loss", linewidth=1.5)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("MSE loss")
    ax1.set_yscale("log")
    ax1.set_title("Training history (loss & lr)")
    ax1.grid(True, linestyle='--', alpha=0.4)
    ax1.legend(loc="upper right")
    ax2 = ax1.twinx()
    ax2.plot(epochs_axis, lr_history, label="learning rate", linewidth=1.5, linestyle='--', color='black')
    ax2.set_ylabel("Learning rate")
    ax2.set_yscale("log")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    plt.tight_layout()
    plt.savefig(history_curve_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[AE {field}] Saved training histroy curve -> {history_curve_path}")

    # --- ALWAYS export scaled AE weights (required) ---
    AE = {}

    enc_w = {k: v.detach().cpu() for k, v in enc.state_dict().items()}
    dec_w = {k: v.detach().cpu() for k, v in dec.state_dict().items()}

    # scale/ref buffers
    scale = dec_w["scale"].numpy().astype("float32")
    ref = dec_w["ref"].numpy().astype("float32")

    # encoder
    AE["en_hidden_sizes"] = en_hidden_sizes 
    num_en_layers = len(en_hidden_sizes) + 1
    for i in range(num_en_layers):
        idx = i * 2         
        layer_num = i + 1   
        orig_key = f"encoder.{idx}.weight_orig"
        mask_key = f"encoder.{idx}.weight_mask"
        weight_key = f"encoder.{idx}.weight"
        bias_key = f"encoder.{idx}.bias"
        if en_layer_type == "prune" and i == 0:
            W_dense = (enc_w[orig_key] * enc_w[mask_key]).numpy().astype("float32")
            W = sp.csr_matrix(W_dense, dtype="float32")
        elif en_layer_type == "sparse" and i == 0:
            W = enc.encoder[idx].sparse_weight
            W = sp.csr_matrix(
                (W.values().detach().cpu().numpy(), W.col_indices().cpu().numpy(), W.crow_indices().cpu().numpy()), 
                shape=W.shape, dtype="float32")
        else:
            W = enc_w[weight_key].numpy().astype("float32")
        b_tensor = enc_w.get(bias_key)
        if b_tensor is not None:
            b = b_tensor.numpy().astype("float32")
        else:
            b = np.zeros(W.shape[0], dtype="float32")

        # scaling conversion
        if i == 0:
            if sp.issparse(W):
                inv_scale = 1.0 / scale.astype(np.float32)
                W = W @ sp.diags(inv_scale, 0, format="csr")
            else:
                W = W / scale[np.newaxis, :]
            b = b - W.dot(ref)
        AE[f"en_W{layer_num}"] = W
        AE[f"en_b{layer_num}"] = b

    # decoder
    AE["de_W1"] = dec_w["decoder.0.weight"].numpy().astype("float32")
    de_b1_tensor = dec_w.get("decoder.0.bias")
    if de_b1_tensor is not None:
        AE["de_b1"] = de_b1_tensor.numpy().astype("float32")
    else:
        AE["de_b1"] = np.zeros(AE["de_W1"].shape[0], dtype="float32")
    if de_layer_type == "prune":
        de_W2_dense = (dec_w["decoder.2.weight_orig"] * dec_w["decoder.2.weight_mask"]).numpy().astype("float32")
        de_W2 = sp.csr_matrix(de_W2_dense, dtype="float32")
    elif de_layer_type == "sparse":
        W = dec.decoder[-1].sparse_weight
        de_W2 = sp.csr_matrix(
            (W.values().detach().cpu().numpy(), W.col_indices().cpu().numpy(), W.crow_indices().cpu().numpy()), 
            shape=W.shape, dtype="float32")
    else:
        de_W2 = dec_w["decoder.2.weight"].numpy().astype("float32")
    de_b2_tensor = dec_w.get("decoder.2.bias")
    if de_b2_tensor is not None:
        de_b2 = de_b2_tensor.numpy().astype("float32")
    else:
        de_b2 = np.zeros(de_W2.shape[0], dtype="float32")

    # scaling conversion
    if sp.issparse(de_W2):
        AE["de_W2"] = sp.diags(scale, 0, format="csr") @ de_W2
    else:
        AE["de_W2"] = scale[:, np.newaxis] * de_W2
    AE["de_b2"] = de_b2 * scale + ref

    # pick a base name: if ckpt exists, mirror it; else create a name
    if ckpt_path is not None:
        ae_scaled_path = ckpt_path.replace(".pth", "_AE_scaled.pkl")
    else:
        # same tag but without .pth
        ae_scaled_path = os.path.join(out_dir, f"{model_tag}_AE_scaled.pkl")
    with open(ae_scaled_path, "wb") as f:
        pickle.dump(AE, f)
    print(f"[AE {field}] Exported scaled AE weights -> {ae_scaled_path}")

    # final reconstruction errors
    train_eval_loader = DataLoader(TensorDataset(Xtr), batch_size=batch_size, shuffle=False, drop_last=False)
    val_eval_loader = DataLoader(TensorDataset(Xva), batch_size=batch_size, shuffle=False, drop_last=False)
    train_err = reconstruction_error_mean(enc, dec, train_eval_loader, device=device)
    val_err = reconstruction_error_mean(enc, dec, val_eval_loader, device=device)
    print(f"[AE {field}] TRAIN reconstruction error (mean) = {train_err:.6e}")
    print(f"[AE {field}] VAL reconstruction error (mean) = {val_err:.6e}")

    test_err = None
    # if X_test_all is not None:
        # Xte = torch.from_numpy(X_test_all).float()
    if X_test is not None:
        Xte = torch.from_numpy(X_test).float()
        test_loader = DataLoader(TensorDataset(Xte), batch_size=batch_size, shuffle=False, drop_last=False)
        test_err = reconstruction_error_mean(enc, dec, test_loader, device=device)
        print(f"[AE {field}] TEST reconstruction error (mean) = {test_err:.6e}")

    return {
        "field": field,
        "ckpt_path": ckpt_path,              
        "ae_scaled_path": ae_scaled_path,   
        "best_val_loss": float(best_val_loss),
        "train_wall_s": float(t1 - t0),
        # "train_M": int(Mtr),
        # "train_M_train": int(train_idx.size),
        # "train_M_val": int(val_idx.size),
        # "test_M": None if X_test_all is None else int(X_test_all.shape[0]),
        "train_M": int(Mtr),
        "val_M": int(Mva),
        "test_M": None if X_test is None else int(X_test.shape[0]),
        "train_recon_err_mean": train_err,
        "val_recon_err_mean": val_err,
        "test_recon_err_mean": test_err,
        "enc_params": enc_params,
        "dec_params": dec_params,
        "total_params": total_params,
        "completed_epoch": int(completed_epoch),
        "stop_reason": stop_reason,
        "time_limit_reached": bool(time_limit_reached),
    }


# -----------------------------
# Main CLI
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser("Train AE for DD-ROM (u/v/p separately; multiple fields in one call).")

    ap.add_argument("--results_root", required=True)
    ap.add_argument("--train_split", default="train")
    ap.add_argument("--test_split", default="test")

    # case selection
    ap.add_argument("--train_case_start", type=int, default=None)
    ap.add_argument("--train_case_end", type=int, default=None)
    ap.add_argument("--train_case_ids", nargs="+", type=int, default=None)
    ap.add_argument("--test_case_start", type=int, default=None)
    ap.add_argument("--test_case_end", type=int, default=None)
    ap.add_argument("--test_case_ids", nargs="+", type=int, default=None)

    ap.add_argument("--fields", nargs="+", default=["u", "v", "p", "uv"], choices=["u", "v", "p", "uv"])

    ap.add_argument("--val_mode", type=str, default="random", choices=["random", "separate"])
    ap.add_argument("--train_ratio", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--val_split", default="val")
    ap.add_argument("--val_case_start", type=int, default=None)
    ap.add_argument("--val_case_end", type=int, default=None)
    ap.add_argument("--val_case_ids", nargs="+", type=int, default=None)

    ap.add_argument("--batch_size", type=int, default=100)

    # model + hparams
    ap.add_argument("--latent_size", type=int, default=5)
    ap.add_argument("--activation", type=str, default="silu", choices=["silu", "sigmoid", "tanh"])
    ap.add_argument("--no_bias", action="store_false", dest="bias")
    ap.add_argument("--en_layer_type", type=str, default="sparse", choices=["dense", "prune", "sparse"])
    ap.add_argument("--de_layer_type", type=str, default="sparse", choices=["dense", "prune", "sparse"])
    ap.add_argument("--en_hidden_sizes", nargs="+", type=int, default=[800],)
    ap.add_argument("--mask_type", type=str, default="new", choices=["new", "knn","old", "1band"])

    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--b", type=int, default=2)
    ap.add_argument("--db", type=int, default=1)

    # training config
    ap.add_argument("--num_epochs", type=int, default=10000)
    ap.add_argument("--print_interval", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr_patience", type=int, default=300)
    ap.add_argument("--early_stop_patience", type=int, default=600)

    # normalization
    ap.add_argument("--norm_mode", type=str, default="global", choices=["per_dof", "global", "none"])
    ap.add_argument("--norm_kind", type=str, default="standardize", choices=["maxabs", "standardize", "minmax11", "minmax01", "none"])
    ap.add_argument("--norm_eps", type=float, default=1e-12)

    # output
    ap.add_argument("--model_root", default="ddrom/models")
    ap.add_argument("--tag", default="ae", help="subfolder name under model_root/nsub_XXxYY/")
    ap.add_argument("--save_summary", action="store_true")
    ap.add_argument("--resume_ckpt", action="store_true", help="Resume from the auto checkpoint path for each field.")
    ap.add_argument("--max_train_hours", type=float, default=None, help="Maximum wall time for the whole training run.")

    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    args = ap.parse_args()

    device = torch.device(args.device)
    run_start_time = time.time()
    max_train_seconds = None if args.max_train_hours is None else float(args.max_train_hours) * 3600.0

    # resolve case selectors
    train_start = args.train_case_start 
    train_end   = args.train_case_end   
    test_start  = args.test_case_start  
    test_end    = args.test_case_end   
    val_start   = args.val_case_start
    val_end     = args.val_case_end
    train_ids   = args.train_case_ids
    test_ids    = args.test_case_ids
    val_ids     = args.val_case_ids

    try:
        validate_case_selector("train", train_start, train_end, train_ids)
        validate_case_selector("test", test_start, test_end, test_ids)
        validate_case_selector("val", val_start, val_end, val_ids)
        if args.val_mode != "separate" and val_ids is not None:
            raise ValueError("--val_case_ids requires --val_mode separate")
    except ValueError as exc:
        ap.error(str(exc))

    train_cases = list_case_dirs(args.results_root, args.train_split, train_start, train_end, train_ids)
    test_cases  = list_case_dirs(args.results_root, args.test_split,  test_start,  test_end,  test_ids)
    val_cases: List[str] = []
    if args.val_mode == "separate":
        val_cases = list_case_dirs(args.results_root, args.val_split, val_start, val_end, val_ids)

    if not train_cases:
        raise RuntimeError("No TRAIN cases found. Check --results_root/--train_split/--train_case_*.")
    if not test_cases:
        print("[WARN] No TEST cases found (test eval will be skipped).")
    if args.val_mode == "separate" and not val_cases:
        raise RuntimeError("No VAL cases found in separate mode. Check --val_split/--val_case_*.")

    # cfg from first train case
    cfg0, _, _ = load_case_npz(train_cases[0])
    nsub_tag = f"nsub_{cfg0.nsub_x:02d}x{cfg0.nsub_y:02d}"
    out_dir = os.path.join(args.model_root, nsub_tag, args.tag)
    ensure_dir(out_dir)

    print("======================================")
    print("[AE] Config")
    print(f"  device           : {device}")
    print(f"  results_root     : {args.results_root}")
    train_selector = format_case_selector(train_start, train_end, train_ids)
    test_selector = format_case_selector(test_start, test_end, test_ids)
    print(f"  train cases      : {len(train_cases)} ({train_selector})")
    print(f"  test cases       : {len(test_cases)} ({test_selector})")
    print(f"  val_mode         : {args.val_mode}")
    if args.val_mode == "separate":
        val_selector = format_case_selector(val_start, val_end, val_ids)
        print(f"  val split        : {args.val_split}")
        print(f"  val cases        : {len(val_cases)} ({val_selector})")
    else:
        print(f"  train_ratio      : {args.train_ratio}")
    print(f"  fields           : {args.fields}")
    # print(f"  train_ratio      : {args.train_ratio}")
    print(f"  seed             : {args.seed}")
    print(f"  batch_size       : {args.batch_size}")
    print(f"  latent_size      : {args.latent_size}")
    if args.en_layer_type == "sparse" or args.en_layer_type == "prune":
        print(f"  en_hidden_sizes   : Will be set based on connectivity")
    else:
        print(f"  en_hidden_sizes   : {args.en_hidden_sizes}")
    print(f"  en/de layer_type : {args.en_layer_type} / {args.de_layer_type}")
    print(f"  mask_type        : {args.mask_type}")
    print(f"  mask k,b,db      : {args.k}, {args.b}, {args.db}")
    print(f"  activation       : {args.activation}")
    print(f"  bias             : {args.bias}")
    print(f"  norm_mode/kind   : {args.norm_mode} / {args.norm_kind}")
    print(f"  epochs           : {args.num_epochs}")
    print(f"  lr               : {args.lr}")
    print(f"  lr_patience      : {args.lr_patience}")
    print(f"  early_stop       : {args.early_stop_patience}")
    print(f"  resume_ckpt      : {args.resume_ckpt}")
    print(f"  max_train_hours  : {args.max_train_hours}")
    print(f"  checkpoint       : always")
    print(f"  out_dir          : {out_dir}")
    print("======================================")

    summary: Dict[str, Any] = {
        "results_root": args.results_root,
        "train_split": args.train_split,
        "test_split": args.test_split,
        "train_case_start": train_start,
        "train_case_end": train_end,
        "train_case_ids": train_ids,
        "test_case_start": test_start,
        "test_case_end": test_end,
        "test_case_ids": test_ids,
        "val_mode": args.val_mode,
        "val_split": args.val_split if args.val_mode == "separate" else None,
        "val_case_start": val_start if args.val_mode == "separate" else None,
        "val_case_end": val_end if args.val_mode == "separate" else None,
        "val_case_ids": val_ids if args.val_mode == "separate" else None,
        "grid": cfg0.__dict__,
        "fields": args.fields,
        "per_field": {},
        "norm_mode": args.norm_mode,
        "norm_kind": args.norm_kind,
        "bias": args.bias,
        "resume_ckpt": bool(args.resume_ckpt),
        "max_train_hours": args.max_train_hours,
    }

    # Build X_test per field once
    for field in args.fields:
        print(f"\n[AE] ===== Field: {field} =====")
        print(f"[AE {field}] Loading TRAIN samples into memory...")
        # cfg_tr, X_train_all = collect_field_samples(train_cases, field=field)
        cfg_tr, X_train_source = collect_field_samples(train_cases, field=field)
        if cfg_tr != cfg0:
            raise ValueError("TRAIN config mismatch.")

        if args.val_mode == "random":
            train_idx, val_idx = make_train_val_indices(
                X_train_source.shape[0],
                train_ratio=args.train_ratio,
                seed=args.seed,
            )
            X_train = X_train_source[train_idx]
            X_val = X_train_source[val_idx]
            train_ratio = args.train_ratio
        else:
            print(f"[AE {field}] Loading VAL samples into memory...")
            cfg_val, X_val = collect_field_samples(val_cases, field=field)
            if cfg_val != cfg0:
                raise ValueError("VAL config mismatch vs TRAIN.")
            X_train = X_train_source
            train_ratio = X_train.shape[0] / (X_train.shape[0]+X_val.shape[0])

        # X_test_all = None
        X_test = None
        if test_cases:
            print(f"[AE {field}] Loading TEST samples into memory...")
            # cfg_te, X_test_all = collect_field_samples(test_cases, field=field)
            cfg_te, X_test = collect_field_samples(test_cases, field=field)
            if cfg_te != cfg0:
                raise ValueError("TEST config mismatch vs TRAIN.")
            
        model_tag = (
            f"ae_{field}_"
            f"{args.en_layer_type}-{args.de_layer_type}_"
            f"mask{args.mask_type}_"
            f"act{args.activation.lower()}_"
            f"nm{args.norm_mode}_nk{args.norm_kind}_bias{'T' if args.bias else 'F'}_"
            f"h{'-'.join(map(str, args.en_hidden_sizes))}_z{args.latent_size}_"
            f"b{args.b}_db{args.db}_k{args.k}_"
            f"val{args.val_mode}_"
            f"seed{args.seed}_tr{train_ratio}_lr{args.lr}"
            f"_epoch{args.num_epochs}_lrpat{args.lr_patience}_espat{args.early_stop_patience}"
        )

        info = train_one_field(
            field=field,
            # X_train_all=X_train_all,
            # X_test_all=X_test_all,
            X_train=X_train,
            X_val=X_val,
            X_test=X_test,
            cfg0=cfg0,
            out_dir=out_dir,
            model_tag=model_tag,
            device=device,
            # train_ratio=args.train_ratio,
            # seed=args.seed,
            norm_mode=args.norm_mode,
            norm_kind=args.norm_kind,
            norm_eps=args.norm_eps,
            latent_size=args.latent_size,
            activation=args.activation,
            bias=args.bias,
            en_layer_type=args.en_layer_type,
            de_layer_type=args.de_layer_type,
            en_hidden_sizes=args.en_hidden_sizes,
            mask_type=args.mask_type,
            k=args.k,
            b=args.b,
            db=args.db,
            num_epochs=args.num_epochs,
            print_interval=args.print_interval,
            lr=args.lr,
            lr_patience=args.lr_patience,
            early_stop_patience=args.early_stop_patience,
            batch_size=args.batch_size,
            resume_ckpt=args.resume_ckpt,
            run_start_time=run_start_time,
            max_train_seconds=max_train_seconds,
        )
        summary["per_field"][field] = info
        if info.get("time_limit_reached"):
            print("\n[AE] Time limit reached. Stopping before the next field.")
            break

    if args.save_summary:
        ts = time.strftime("%Y%m%d_%H%M%S")

        fields_tag = "".join(args.fields)  # e.g., "uvp" or "u"
        tr_rng = case_selector_tag("tr", train_start, train_end, train_ids)
        te_rng = case_selector_tag("te", test_start, test_end, test_ids)

        hp_tag = (
            f"{args.en_layer_type}-{args.de_layer_type}_"
            f"mask{args.mask_type}_"
            f"act{args.activation.lower()}_"
            f"nm{args.norm_mode}_nk{args.norm_kind}_bias{'T' if args.bias else 'F'}_"
            f"h{'-'.join(map(str, args.en_hidden_sizes))}_z{args.latent_size}_"
            f"b{args.b}_db{args.db}_k{args.k}_"
            f"val{args.val_mode}_"
            f"seed{args.seed}_tr{train_ratio}_lr{args.lr}"
            f"_epoch{args.num_epochs}_lrpat{args.lr_patience}_espat{args.early_stop_patience}"
        )

        fname = f"train_summary_{tr_rng}_{te_rng}_ae_{fields_tag}_{hp_tag}_{ts}.json"
        unique_path = os.path.join(out_dir, fname)

        write_json(unique_path, summary)
        print(f"\n[AE] Wrote summary (unique) -> {unique_path}")

    print("\n[AE] Done.")


if __name__ == "__main__":
    main()

'''
nohup python -u ddrom/train/train_ae.py \
    --model_root ddrom/models_mu_test-dir \
    --results_root results_3x3_mu_test-dir \
    --tag ae_doe_kist_tr8_10 \
    --train_case_start 8 --train_case_end 10 \
    --test_case_ids 0 \
    --val_mode separate --val_split val \
    --fields u \
    --batch_size 45 \
    --norm_mode none --norm_kind none \
    --latent_size 25 --no_bias --activation silu \
    --en_layer_type dense --de_layer_type prune \
    --en_hidden_sizes 300 200 100 \
    --mask_type 1band --b 144 --db 5300 --k 0 \
    --num_epochs 50000 --print_interval 100 \
    --lr 1e-4 --lr_patience 1000 \
    --early_stop_patience 6000 \
    --device cuda:0 \
    --save_summary --max_train_hours 6 > logs_mu_ae_doe_kist_test-dir/tr8_10/log_ae_u_lat25_deprune_b144_db5300_k0_mask1band_endense_h300-200-100_none_none_silu_lr1e-4_epoch50k_lrpat1k_espat6k.out 2>&1 &

nohup python -u ddrom/train/train_ae.py \
    --model_root ddrom/models_mu_test-dir \
    --results_root results_3x3_mu_test-dir \
    --tag ae_doe_kist_tr8_10 \
    --train_case_start 8 --train_case_end 10 \
    --test_case_ids 0 \
    --val_mode separate --val_split val \
    --fields u \
    --batch_size 45 \
    --norm_mode none --norm_kind none \
    --latent_size 25 --no_bias --activation silu \
    --en_layer_type dense --de_layer_type prune \
    --en_hidden_sizes 300 200 100 \
    --mask_type 1band --b 144 --db 5300 --k 0 \
    --num_epochs 50000 --print_interval 100 \
    --lr 1e-4 --lr_patience 500000 \
    --early_stop_patience 500000 \
    --device cuda:3 \
    --save_summary --max_train_hours 12 > logs_mu_ae_doe_kist_test-dir/tr8_10/log_ae_u_lat25_deprune_b144_db5300_k0_mask1band_endense_h300-200-100_none_none_silu_lr1e-4_epoch50k_lrpat50k_espat50k.out 2>&1 &

nohup python -u ddrom/train/train_ae.py \
    --model_root ddrom/models_mu_test-dir \
    --results_root results_3x3_mu_test-dir \
    --tag ae_doe_kist_tr8_10 \
    --train_case_start 8 --train_case_end 10 \
    --test_case_ids 0 \
    --val_mode separate --val_split val \
    --fields u \
    --batch_size 45 \
    --norm_mode none --norm_kind none \
    --latent_size 25 --no_bias --activation silu \
    --en_layer_type dense --de_layer_type prune \
    --en_hidden_sizes 300 200 100 \
    --mask_type 1band --b 144 --db 5300 --k 0 \
    --num_epochs 50000 --print_interval 100 \
    --lr 1e-3 --lr_patience 1000 \
    --early_stop_patience 6000 \
    --device cuda:1 \
    --save_summary --max_train_hours 6 > logs_mu_ae_doe_kist_test-dir/tr8_10/log_ae_u_lat25_deprune_b144_db5300_k0_mask1band_endense_h300-200-100_none_none_silu_lr1e-3_epoch50k_lrpat1k_espat6k.out 2>&1 &

nohup python -u ddrom/train/train_ae.py \
    --model_root ddrom/models_mu_test-dir \
    --results_root results_3x3_mu_test-dir \
    --tag ae_doe_kist_tr8_10 \
    --train_case_start 8 --train_case_end 10 \
    --test_case_ids 0 \
    --val_mode separate --val_split val \
    --fields u \
    --batch_size 45 \
    --norm_mode none --norm_kind none \
    --latent_size 25 --no_bias --activation silu \
    --en_layer_type dense --de_layer_type prune \
    --en_hidden_sizes 300 200 100 \
    --mask_type 1band --b 144 --db 5300 --k 0 \
    --num_epochs 50000 --print_interval 100 \
    --lr 1e-3 --lr_patience 500000 \
    --early_stop_patience 500000 \
    --device cuda:2 \
    --save_summary --max_train_hours 12 > logs_mu_ae_doe_kist_test-dir/tr8_10/log_ae_u_lat25_deprune_b144_db5300_k0_mask1band_endense_h300-200-100_none_none_silu_lr1e-3_epoch50k_lrpat50k_espat50k.out 2>&1 &

nohup python -u ddrom/train/train_ae.py \
    --model_root ddrom/models_ang_sp \
    --results_root results_03x03_ang_sp \
    --tag ae_kist \
    --val_mode separate --val_split val \
    --fields u \
    --batch_size 900 \
    --norm_mode none \
    --norm_kind none \
    --latent_size 10 \
    --no_bias \
    --activation silu \
    --en_layer_type dense \
    --de_layer_type prune \
    --en_hidden_sizes 800 \
    --mask_type knn \
    --b 200 --db 20 --k 5 \
    --num_epochs 10000 \
    --print_interval 100 \
    --lr 1e-3 --lr_patience 300 \
    --early_stop_patience 600 \
    --device cuda:0 \
    --save_summary > logs_ang_sp/log_kist_ae_u_lat10_deprune_b200_db20_k5_maskknn_endense_h800_none_none_silu_lr1e-3_epoch10000_lrpat300_espat600.out 2>&1 &

nohup python -u ddrom/train/train_ae.py \
    --model_root ddrom/models_ang_sp \
    --results_root results_03x03_ang_sp \
    --tag ae_kist \
    --val_mode separate --val_split val \
    --fields v \
    --batch_size 900 \
    --norm_mode none \
    --norm_kind none \
    --latent_size 10 \
    --no_bias \
    --activation silu \
    --en_layer_type dense \
    --de_layer_type prune \
    --en_hidden_sizes 800 \
    --mask_type knn \
    --b 200 --db 20 --k 5 \
    --num_epochs 10000 \
    --print_interval 100 \
    --lr 1e-3 --lr_patience 300 \
    --early_stop_patience 600 \
    --device cuda:1 \
    --save_summary > logs_ang_sp/log_kist_ae_v_lat10_deprune_b200_db20_k5_maskknn_endense_h800_none_none_silu_lr1e-3_epoch10000_lrpat300_espat600.out 2>&1 &

nohup python -u ddrom/train/train_ae.py \
    --model_root ddrom/models_ang_sp \
    --results_root results_03x03_ang_sp \
    --tag ae_kist \
    --val_mode separate --val_split val \
    --fields p \
    --batch_size 900 \
    --norm_mode none \
    --norm_kind none \
    --latent_size 10 \
    --no_bias \
    --activation silu \
    --en_layer_type dense \
    --de_layer_type prune \
    --en_hidden_sizes 800 \
    --mask_type knn \
    --b 200 --db 20 --k 5 \
    --num_epochs 10000 \
    --print_interval 100 \
    --lr 1e-3 --lr_patience 300 \
    --early_stop_patience 600 \
    --device cuda:2 \
    --save_summary > logs_ang_sp/log_kist_ae_p_lat10_deprune_b200_db20_k5_maskknn_endense_h800_none_none_silu_lr1e-3_epoch10000_lrpat300_espat600.out 2>&1 &

nohup python -u ddrom/train/train_ae.py \
    --model_root ddrom/models_ang \
    --results_root results_03x03_ang \
    --tag ae_kist \
    --val_mode separate --val_split val \
    --fields u \
    --batch_size 450 \
    --norm_mode none \
    --norm_kind none \
    --latent_size 10 \
    --no_bias \
    --activation silu \
    --en_layer_type dense \
    --de_layer_type prune \
    --en_hidden_sizes 800 \
    --mask_type knn \
    --b 200 --db 20 --k 5 \
    --num_epochs 10000 \
    --print_interval 100 \
    --lr 1e-3 --lr_patience 300 \
    --early_stop_patience 600 \
    --device cuda:3 \
    --save_summary > logs_ang/log_kist_ae_u_lat10_deprune_b200_db20_k5_maskknn_endense_h800_none_none_silu_lr1e-3_epoch10000_lrpat300_espat600.out 2>&1 &

nohup python -u ddrom/train/train_ae.py \
    --model_root ddrom/models_ang \
    --results_root results_03x03_ang \
    --tag ae_kist \
    --val_mode separate --val_split val \
    --fields v \
    --batch_size 450 \
    --norm_mode none \
    --norm_kind none \
    --latent_size 10 \
    --no_bias \
    --activation silu \
    --en_layer_type dense \
    --de_layer_type prune \
    --en_hidden_sizes 800 \
    --mask_type knn \
    --b 200 --db 20 --k 5 \
    --num_epochs 10000 \
    --print_interval 100 \
    --lr 1e-3 --lr_patience 300 \
    --early_stop_patience 600 \
    --device cuda:3 \
    --save_summary > logs_ang/log_kist_ae_v_lat10_deprune_b200_db20_k5_maskknn_endense_h800_none_none_silu_lr1e-3_epoch10000_lrpat300_espat600.out 2>&1 &

nohup python -u ddrom/train/train_ae.py \
    --model_root ddrom/models_ang \
    --results_root results_03x03_ang \
    --tag ae_kist \
    --val_mode separate --val_split val \
    --fields p \
    --batch_size 450 \
    --norm_mode none \
    --norm_kind none \
    --latent_size 10 \
    --no_bias \
    --activation silu \
    --en_layer_type dense \
    --de_layer_type prune \
    --en_hidden_sizes 800 \
    --mask_type knn \
    --b 200 --db 20 --k 5 \
    --num_epochs 10000 \
    --print_interval 100 \
    --lr 1e-3 --lr_patience 300 \
    --early_stop_patience 600 \
    --device cuda:0 \
    --save_summary > logs_ang/log_kist_ae_p_lat10_deprune_b200_db20_k5_maskknn_endense_h800_none_none_silu_lr1e-3_epoch10000_lrpat300_espat600.out 2>&1 &

nohup python -u ddrom/train/train_ae.py \
    --model_root ddrom/models_ang_sp \
    --results_root results_03x03_ang_sp \
    --tag ae_kist \
    --val_mode separate --val_split val \
    --fields u \
    --batch_size 900 \
    --norm_mode none \
    --norm_kind none \
    --latent_size 20 \
    --no_bias \
    --activation silu \
    --en_layer_type dense \
    --de_layer_type prune \
    --en_hidden_sizes 1600 \
    --mask_type knn \
    --b 400 --db 40 --k 5 \
    --num_epochs 10000 \
    --print_interval 100 \
    --lr 5e-4 --lr_patience 300 \
    --early_stop_patience 600 \
    --device cuda:1 \
    --save_summary > logs_ang_sp/log_kist_ae_u_lat20_deprune_b400_db40_k5_maskknn_endense_h1600_none_none_silu_lr5e-4_epoch10000_lrpat300_espat600.out 2>&1 &

nohup python -u ddrom/train/train_ae.py \
    --model_root ddrom/models_ang_sp \
    --results_root results_03x03_ang_sp \
    --tag ae_kist \
    --val_mode separate --val_split val \
    --fields v \
    --batch_size 900 \
    --norm_mode none \
    --norm_kind none \
    --latent_size 20 \
    --no_bias \
    --activation silu \
    --en_layer_type dense \
    --de_layer_type prune \
    --en_hidden_sizes 1600 \
    --mask_type knn \
    --b 400 --db 40 --k 5 \
    --num_epochs 10000 \
    --print_interval 100 \
    --lr 5e-4 --lr_patience 300 \
    --early_stop_patience 600 \
    --device cuda:2 \
    --save_summary > logs_ang_sp/log_kist_ae_v_lat20_deprune_b400_db40_k5_maskknn_endense_h1600_none_none_silu_lr5e-4_epoch10000_lrpat300_espat600.out 2>&1 &

nohup python -u ddrom/train/train_ae.py \
    --model_root ddrom/models_ang_sp \
    --results_root results_03x03_ang_sp \
    --tag ae_kist \
    --val_mode separate --val_split val \
    --fields p \
    --batch_size 900 \
    --norm_mode none \
    --norm_kind none \
    --latent_size 20 \
    --no_bias \
    --activation silu \
    --en_layer_type dense \
    --de_layer_type prune \
    --en_hidden_sizes 1600 \
    --mask_type knn \
    --b 400 --db 40 --k 5 \
    --num_epochs 10000 \
    --print_interval 100 \
    --lr 5e-4 --lr_patience 300 \
    --early_stop_patience 600 \
    --device cuda:0 \
    --save_summary > logs_ang_sp/log_kist_ae_p_lat20_deprune_b400_db40_k5_maskknn_endense_h1600_none_none_silu_lr5e-4_epoch10000_lrpat300_espat600.out 2>&1 &
'''