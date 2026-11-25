import time
import os
import math
from typing import Callable, Optional, Tuple, Dict, Any, Union

import numpy as np
import scipy.sparse as sp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib as mpl
import cmasher as cmr
import pickle

def build_gmres_preconditioner_ilut(
    A: sp.spmatrix,
    drop_tol: float = 1e-4,
    fill_factor: float = 10.0,
    diag_pivot_thresh: float = 0.0,
    permc_spec: str = "COLAMD",
    equil: bool = True,
) -> sp.linalg.LinearOperator:
    """
    Build a GMRES-ready preconditioner M such that M(v) ≈ A^{-1} v
    using ILUT (SciPy: sp.linalg.spilu). Works well for many nonsymmetric problems.

    Usage:
        M = build_gmres_preconditioner_ilut(A, ...)
        x, info = sp.linalg.gmres(A, b, M=M, ...)

    Parameters
    ----------
    A : sp.spmatrix
        Sparse square matrix.
    drop_tol : float
        Drop tolerance for ILUT. Smaller -> stronger but more fill/memory.
    fill_factor : float
        Fill factor for ILUT. Larger -> stronger but more memory.
    diag_pivot_thresh : float
        Pivot threshold for stability (0.0~0.1 commonly).
    permc_spec : str
        Column permutation strategy ("COLAMD" is a good default).
    equil : bool
        If True, apply cheap diagonal row/col scaling before ILU.

    Returns
    -------
    M : sp.linalg.LinearOperator
        LinearOperator that applies approximate inverse: v -> M^{-1} v.
    """
    if not sp.isspmatrix(A):
        raise TypeError("A must be a SciPy sparse matrix.")
    if A.shape[0] != A.shape[1]:
        raise ValueError("A must be square.")
    n = A.shape[0]

    A_csc = A.tocsc()

    if equil:
        # Simple diagonal equilibration using row/col absolute sums.
        abs_row = np.asarray(np.abs(A_csc).sum(axis=1)).ravel()
        abs_col = np.asarray(np.abs(A_csc).sum(axis=0)).ravel()

        dr = 1.0 / np.where(abs_row > 0, abs_row, 1.0)
        dc = 1.0 / np.where(abs_col > 0, abs_col, 1.0)

        Dr = sp.diags(np.sqrt(dr), format="csc")
        Dc = sp.diags(np.sqrt(dc), format="csc")

        A_eq = Dr @ A_csc @ Dc

        ilu = sp.linalg.spilu(
            A_eq,
            drop_tol=drop_tol,
            fill_factor=fill_factor,
            diag_pivot_thresh=diag_pivot_thresh,
            permc_spec=permc_spec,
        )

        def apply_prec(v: np.ndarray) -> np.ndarray:
            v = np.asarray(v)
            return (Dc @ ilu.solve(Dr @ v))

        return sp.linalg.LinearOperator((n, n), matvec=apply_prec, dtype=A.dtype)

    # No equilibration
    ilu = sp.linalg.spilu(
        A_csc,
        drop_tol=drop_tol,
        fill_factor=fill_factor,
        diag_pivot_thresh=diag_pivot_thresh,
        permc_spec=permc_spec,
    )
    return sp.linalg.LinearOperator((n, n), matvec=ilu.solve, dtype=A.dtype)

def build_field_split_preconditioner_uv_pmean0(
    J,
    *,
    Nu, Nv, Np,
    # ILU options for velocity (the combined u,v block)
    vel_drop_tol=1e-4,
    vel_fill_factor=10,
    # Pressure+constraint solver options: "splu" recommended (fast and robust for small systems)
    p_solver="splu",
    p_drop_tol=1e-4,
    p_fill_factor=10,
    # SuperLU options (integers!)
    permc_spec="COLAMD",
    diag_pivot_thresh=0.1,
):
    """
    Build a GMRES preconditioner for x=[u; v; p; lambda] with mean(p)=0 constraint.
    Assumes J is sparse and ordered as [u, v, p, lambda].

    Returns
    -------
    M : LinearOperator
        Left preconditioner to pass as gmres(..., M=M)
    meta : dict
        Useful objects (ilu factors) for reuse/debug.
    """
    n_vel = Nu + Nv
    n_tot = n_vel + Np + 1
    if J.shape != (n_tot, n_tot):
        raise ValueError(f"J.shape={J.shape} but expected {(n_tot, n_tot)}")

    J = J.tocsc()  # factorization-friendly

    # --- Extract blocks ---
    # velocity block: [u;v] rows/cols
    A = J[:n_vel, :n_vel].tocsc()

    # pressure+lambda block:
    # rows/cols corresponding to [p; lambda]
    P = J[n_vel:, n_vel:].tocsc()   # shape (Np+1, Np+1)

    # --- Factorize velocity block approx: ILU ---
    iluA = sp.linalg.spilu(
        A,
        drop_tol=float(vel_drop_tol),
        fill_factor=float(vel_fill_factor),
        permc_spec=permc_spec,
        diag_pivot_thresh=float(diag_pivot_thresh),
        relax=0,
        panel_size=10,
    )

    # --- Factorize pressure+constraint block ---
    # Option 1: direct LU (usually robust for (Np+1) moderate size)
    # Option 2: ILU if LU too expensive
    if p_solver == "splu":
        # splu requires nonsingular; with stabilization + constraint it's typically OK,
        # but if it fails you can switch to "spilu".
        luP = sp.linalg.splu(P, permc_spec=permc_spec, diag_pivot_thresh=float(diag_pivot_thresh))
        solveP = luP.solve
        facP = luP
    elif p_solver == "spilu":
        iluP = sp.linalg.spilu(
            P,
            drop_tol=float(p_drop_tol),
            fill_factor=float(p_fill_factor),
            permc_spec=permc_spec,
            diag_pivot_thresh=float(diag_pivot_thresh),
            relax=0,
            panel_size=10,
        )
        solveP = iluP.solve
        facP = iluP
    else:
        raise ValueError("p_solver must be 'splu' or 'spilu'")

    C = J[n_vel:, :n_vel].tocsc()  
    def apply_prec(r):
        r = np.asarray(r).ravel()
        if r.size != n_tot:
            raise ValueError("dimension mismatch")

        r_vel = r[:n_vel]
        r_p   = r[n_vel:]  # includes lambda component

        z_vel = iluA.solve(r_vel)
        # z_p   = solveP(r_p)
        r_p_hat = r_p - C @ z_vel
        z_p = solveP(r_p_hat)

        return np.concatenate([z_vel, z_p])

    M = sp.linalg.LinearOperator((n_tot, n_tot), matvec=apply_prec, dtype=J.dtype)
    meta = {"ilu_vel": iluA, "p_factor": facP, "n_vel": n_vel, "n_tot": n_tot}
    return M, meta


# -----------------------------
# Angles, Sparsities, Jitters helpers
# -----------------------------
def array_to_by_sid(arr: Any, nsub_x: int, nsub_y: int, *, cast: Optional[Callable] = None) -> Dict[int, Any]:
    """
    Convert an array whose first dimension is nsub (=nsub_x*nsub_y) into {sid: value}.
    Works for:
      - (nsub,)  -> scalar per sid
      - (nsub,2) -> vector per sid (e.g., jitter dx,dy)
      - (nsub,...) any trailing shape
    """
    nsub = int(nsub_x) * int(nsub_y)
    a = np.asarray(arr)
    if a.shape[0] != nsub:
        raise ValueError(f"Need arr.shape[0]=={nsub} (nsub_x*nsub_y). Got {a.shape[0]} with shape {a.shape}.")
    if cast is None:
        return {sid: a[sid] for sid in range(nsub)}
    else:
        return {sid: cast(a[sid]) for sid in range(nsub)}

# -----------------------------
# FD operators
# -----------------------------
def diff1d_first(n, h):
    """
    1D first-derivative matrix D (n x n) approximating d/dx u(x_i).
    Interior: central differences (u_{i+1}-u_{i-1})/(2h).
    Periodic Boundary: wrap-around central differences.
    """
    diags = np.array([-1/(2*h), 0.0, 1/(2*h)])
    offsets = np.array([-1,0,1])
    D = sp.diags(diags, offsets, shape=(n,n), format='lil')
    # wrap
    D[0, -1] = -1/(2*h)
    D[-1, 0] =  1/(2*h)
    return D.tocsr()

def diff1d_second(n, h):
    """
    1D second-derivative matrix L (n x n) approximating d^2/dx^2 u(x_i).
    Interior: (u_{i-1} - 2u_i + u_{i+1})/h^2.
    Periodic: wrap-around stencil.
    """
    diags = np.array([1/h**2, -2/h**2, 1/h**2])
    offsets = np.array([-1,0,1])
    L = sp.diags(diags, offsets, shape=(n,n), format='lil')
    # wrap
    L[0, -1] = 1/h**2
    L[-1, 0] = 1/h**2
    return L.tocsr()

def build_2d_fd_operators(nx, ny, Lx=1.0, Ly=1.0):
    """
    Build sparse gradient (Dx, Dy) and Laplacian (Lap) matrices
    for a 2D tensor-product grid created with np.meshgrid(..., indexing='ij').

    u_vec ordering: U[i,j] flattened with U.ravel(order='C') => k = i*ny + j.
    """
    hx = Lx/(nx-1)
    hy = Ly/(ny-1)

    # 1D ops
    Dx1 = diff1d_first(nx, hx)   # d/dx
    Dy1 = diff1d_first(ny, hy)   # d/dy
    Lx1 = diff1d_second(nx, hx)  # d2/dx2
    Ly1 = diff1d_second(ny, hy)  # d2/dy2

    Ix = sp.eye(nx, format='csr')
    Iy = sp.eye(ny, format='csr')

    # 2D gradient
    Dx = sp.kron(Dx1, Iy, format='csr')   # (nx*ny) x (nx*ny)
    Dy = sp.kron(Ix, Dy1, format='csr')

    # 2D Laplacian
    Lap = sp.kron(Lx1, Iy, format='csr') + sp.kron(Ix, Ly1, format='csr')

    return Dx, Dy, Lap

def build_I_dt_minus_nu_Lap(Lap, dt, nu):
    """
    Return A = (1/dt) * I - nu * Lap
    Lap : scipy.sparse matrix (square)
    dt  : time step (float)
    nu  : kinematic viscosity (float)
    """
    n = Lap.shape[0]
    I = sp.eye(n, format='csr')
    A = (1.0/dt) * I - nu * Lap
    
    return A

def build_convective_op(u, v, Dx, Dy):
    """
    Build sparse convective operator C = diag(u) @ Dx + diag(v) @ Dy.

    Parameters
    ----------
    u, v : array_like
        Velocity component fields.
        Accepts shape flat (nx*ny,) flattened using order='C'.
    Dx, Dy : scipy.sparse matrices
        Discrete first-derivative operators wrt x, y, sized (N,N),
        where N = nx*ny and ordering k = i*ny + j.
        
    Returns
    -------
    C : scipy.sparse.csr_matrix
        The assembled convective operator.
    """
    # --- diag(u) Dx + diag(v) Dy ---
    uDx = Dx.multiply(u[:, None])
    vDy = Dy.multiply(v[:, None])
    C = (uDx + vDy).tocsr()
 
    return C

# -----------------------------
# Navier–Stokes residual/Jacobian
# -----------------------------
def get_R(u, v, p, Dx, Dy, A, C, un, vn, fx, fy, dt, tauLap=None):
    """
    Computes the residual R = [Rmu; Rmv; Rinc] for an implicit time-stepping Navier-Stokes system.

    Parameters
    ----------
    u, v, p : (N,) ndarray
        Current solution vectors (velocity components and pressure), flattened.
    Dx, Dy  : (N,N) sparse matrices
        Discrete derivative operators.
    A, C(u,v)    : (N,N) sparse matrices
        A: implicit (e.g. I/dt - nu*Lap) operator, C(u,v): convective operator.
    un, vn  : (N,) ndarray
        Previous time step velocity fields.
    fx, fy  : (N,) ndarray
        Forcing terms for u and v equations.
    dt      : float
        Time step size.

    Returns
    -------
    R : (3N,) ndarray
        Concatenated residual: [Rmu, Rmv, Rinc].
    """
    # Momentum equation residuals
    Rmu = A @ u + Dx @ p + C @ u + (-un / dt - fx)
    Rmv = A @ v + Dy @ p + C @ v + (-vn / dt - fy)
    # Incompressibility constraint
    if tauLap is not None:
        Rinc = Dx @ u + Dy @ v -tauLap @ p
    else:
        Rinc = Dx @ u + Dy @ v

    # Concatenate into a single (3N,) vector
    return np.concatenate([Rmu, Rmv, Rinc])

def get_dRdw(u, v, A, Dx, Dy, C, tauLap=None):
    """
    Computes the Jacobian of the residual R(w) with respect to w = [u, v, p],
    split into fixed (linear) and nonlinear (velocity-dependent) block matrices.

    Parameters
    ----------
    u, v : (N,) ndarray
        Velocity components at all grid points (flattened, order='C').
    A, Dx, Dy, C(u,v) : (N,N) sparse matrices
        A: Diffusion + implicit time operator, Dx & Dy: first-derivative operators, C(u,v): convective operator

    Returns
    -------
    fixed_block : (3N,3N) sparse
        [[A,    0,  Dx],
         [0,    A,  Dy],
         [Dx,   Dy, -tauLap]]
    nonlinear_block : (3N,3N) sparse
        [[diag(Dx@u)+C(u,v), diag(Dy@u),        0],
         [diag(Dx@v),        diag(Dy v)+C(u,v), 0],
         [0,                 0,                 0]]
    jacobian_block: fixed_block + nonlinear_block     
    """
    N = u.size
    zero = None

    # --- convection terms ---
    diag_Dxu = sp.diags(Dx @ u, 0, shape=(N,N), format='csr')
    diag_Dyu = sp.diags(Dy @ u, 0, shape=(N,N), format='csr')
    diag_Dxv = sp.diags(Dx @ v, 0, shape=(N,N), format='csr')
    diag_Dyv = sp.diags(Dy @ v, 0, shape=(N,N), format='csr')

    if tauLap is not None:
        jacobian_block = sp.bmat([
            [A+diag_Dxu+C, diag_Dyu,     Dx],
            [diag_Dxv,     A+diag_Dyv+C, Dy],
            [Dx,           Dy,           -tauLap]
        ], format='csr')
    else:
        jacobian_block = sp.bmat([
            [A+diag_Dxu+C, diag_Dyu,     Dx],
            [diag_Dxv,     A+diag_Dyv+C, Dy],
            [Dx,           Dy,           zero]
        ], format='csr')

    return jacobian_block

def augment_kkt_mean_zero_pressure(dRdw, R, p_vec, N):

    cols = np.arange(2 * N, 3 * N)
    G_full = sp.csr_matrix((1/N*np.ones(N), (np.zeros_like(cols), cols)), shape=(1, 3 * N))

    top = sp.hstack([dRdw, (-G_full).transpose().tocsr()], format='csr')
    bot = sp.hstack([G_full, sp.csr_matrix((1, 1))], format='csr')
    J_aug = sp.vstack([top, bot], format='csr')

    c_val = float(p_vec.mean()- 0.0)
    R_aug = np.concatenate([R, np.array([c_val])])
    return J_aug, R_aug

# -----------------------------
# Forcing (your original, unchanged)
# -----------------------------
def _smooth_step01(t: np.ndarray) -> np.ndarray:
    """C1 smooth step: t in [0,1] -> [0,1]."""
    t = np.clip(t, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * t)

def _box_mask_hard(x: np.ndarray, y: np.ndarray, x0, x1, y0, y1) -> np.ndarray:
    return ((x > x0) & (x < x1) & (y > y0) & (y < y1)).astype(float)

def _box_mask_cosine(x: np.ndarray, y: np.ndarray, x0, x1, y0, y1, w: float) -> np.ndarray:
    """
    Smooth box indicator with cosine ramps of thickness w.
    Returns weights in [0,1].
    """
    w = float(w)
    if w <= 0:
        return _box_mask_hard(x, y, x0, x1, y0, y1)

    # ramps on each side
    tx_l = (x - x0) / w
    tx_r = (x1 - x) / w
    ty_b = (y - y0) / w
    ty_t = (y1 - y) / w

    wx = _smooth_step01(tx_l) * _smooth_step01(tx_r)
    wy = _smooth_step01(ty_b) * _smooth_step01(ty_t)
    return wx * wy

def _box_mask_gaussian(x: np.ndarray, y: np.ndarray, x0, x1, y0, y1, sigma: float) -> np.ndarray:
    """
    Smooth blob centered in the box using a Gaussian.
    Not a true 'box', but very smooth (no sharp edges).
    Returns weights in (0,1].
    """
    sigma = float(sigma)
    if sigma <= 0:
        return _box_mask_hard(x, y, x0, x1, y0, y1)

    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    # sigma is in local coordinates (0..1)
    r2 = ((x - cx) ** 2 + (y - cy) ** 2) / (sigma ** 2)
    return np.exp(-0.5 * r2)

def forcing_function_grid(
    time: float,
    X: np.ndarray,
    Y: np.ndarray,
    dir_by_sid: dict = None,
    nsub_x: int = 3,
    nsub_y: int = 3,
    center_box=(0.4, 0.6, 0.4, 0.6),
    smooth: Optional[Tuple[str, float]] = None,   # e.g., ("cosine", 0.05) or ("gaussian", 0.06) or ("sin2", 0.0)
    sparsity_by_sid: Dict[int, Union[int, bool]] = None,   # REQUIRED now
    jitter_by_sid: Dict[int, Tuple[float, float]] = None,  # REQUIRED now
    forces_by_sid: Dict[int, Tuple[float, float]] = None,   # Optional override for force magnitudes (dx,dy) per sid
    apply_time_decay: bool = True,
):
    """
    If smooth is None -> original hard box forcing (exactly your current behavior).
    If smooth=("cosine", w) -> cosine-ramped box (w thickness).
    If smooth=("gaussian", sigma) -> gaussian blob centered in the box (sigma spread).
    - sparsity_by_sid[sid] must exist for every sid in dir_by_sid.
    - If sparsity_by_sid[sid] is 0/False -> disable forcing on that sid.
    - jitter_by_sid[sid] = (dx,dy) shifts center_box by (dx,dy) for that sid.
    """
    # when kind is sin2
    # time_decay = np.maximum(2.0 - 1.5 * time, 0.0) if apply_time_decay else 1.0 

    # initial 90+-10 angles param time decay
    time_decay = np.maximum(2.0 - 0.5 * time, 0.0) if apply_time_decay else 1.0 

    # ang, ang_sp case
    # if apply_time_decay:
    #     if 0.0 <= time <= 4.0:
    #         time_decay = 2*np.sin(0.25 * np.pi * time) ** 2 #changed time decay function: 2 is too much change at t=0, now smoother forcing applied
    #     else:
    #         time_decay = 0.0
    # else:
    #     time_decay = 1.0

    x_local = X - np.floor(X)
    y_local = Y - np.floor(Y)

    x0, x1, y0, y1 = center_box

    sx = np.floor(X).astype(int) % nsub_x
    sy = np.floor(Y).astype(int) % nsub_y
    sid = sx * nsub_y + sy

    forces = np.zeros(X.shape + (2,), dtype=float)

    # defaults
    if sparsity_by_sid is None:
        sparsity_by_sid = {}
    if jitter_by_sid is None:
        jitter_by_sid = {}

    if dir_by_sid is not None and forces_by_sid is None:
        # --- apply direction per sid; multiply by mask weight (soft boundary) ---
        for s, angle_deg in dir_by_sid.items():
            s_int = int(s)
            m = (sid == s_int)
            if not np.any(m):
                continue

            active = bool(sparsity_by_sid.get(s_int, 1))  # default ON
            if not active:
                # keep zeros for this sid
                continue

            dx, dy = jitter_by_sid.get(s_int, (0.0, 0.0))

            # shifted box for this sid
            bx0, bx1 = x0 + dx, x1 + dx
            by0, by1 = y0 + dy, y1 + dy

            # --- weight mask in [0,1] ---
            if smooth is None:
                wmask = _box_mask_hard(x_local, y_local, bx0, bx1, by0, by1)
            else:
                kind, param = smooth
                kind = kind.lower()
                if kind in ("cos", "cosine"):
                    wmask = _box_mask_cosine(x_local, y_local, bx0, bx1, by0, by1, w=float(param))
                elif kind in ("gauss", "gaussian"):
                    wmask = _box_mask_gaussian(x_local, y_local, bx0, bx1, by0, by1, sigma=float(param))
                elif kind in ("sin2", "sin_squared"):
                    wmask = np.sin(np.pi*x_local) * np.sin(np.pi*y_local)
                else:
                    raise ValueError(f"Unknown smooth kind: {kind}. Use ('cosine', w) or ('gaussian', sigma) or None.")

            theta = np.deg2rad(angle_deg)
            v = np.array([np.cos(theta), np.sin(theta)], dtype=float)

            amp = (time_decay * wmask[m])[:, None]  # (num_points_in_sid, 1)
            forces[m, :] = v * amp
    elif forces_by_sid is not None and dir_by_sid is None:
        for s, v in forces_by_sid.items():
            s_int = int(s)
            m = (sid == s_int)
            if not np.any(m):
                continue

            # --- weight mask in [0,1] ---
            if smooth is None:
                wmask = _box_mask_hard(x_local, y_local, x0, x1, y0, y1)
            else:
                kind, param = smooth
                kind = kind.lower()
                if kind in ("cos", "cosine"):
                    wmask = _box_mask_cosine(x_local, y_local, x0, x1, y0, y1, w=float(param))
                elif kind in ("gauss", "gaussian"):
                    wmask = _box_mask_gaussian(x_local, y_local, x0, x1, y0, y1, sigma=float(param))
                elif kind in ("sin2", "sin_squared"):
                    wmask = np.sin(np.pi*x_local) * np.sin(np.pi*y_local)
                else:
                    raise ValueError(f"Unknown smooth kind: {kind}. Use ('cosine', w) or ('gaussian', sigma) or None.")

            amp = (time_decay * wmask[m])[:, None]  # (num_points_in_sid, 1)
            forces[m, :] = v * amp

    return forces

# -----------------------------
# Main FOM solver (save_every added)
# -----------------------------
def run_fom_simulation(nx=80, ny=80, Lx=2.0, Ly=2.0,
                       nt=50, dt=1e-3, nu=1e-4,
                       tau=1e-4*(2/79)**2,
                       forcing_fun=None,
                       forcing_kwargs=None,
                       verbose=False,
                       save_every: int = 1,
                       solver: str = "direct",
                       check_point_path = None):
    
    x = np.linspace(0, Lx, nx)
    y = np.linspace(0, Ly, ny)
    X, Y = np.meshgrid(x, y, indexing="ij")

    Dx, Dy, Lap = build_2d_fd_operators(nx, ny, Lx, Ly)
    A = build_I_dt_minus_nu_Lap(Lap, dt, nu)

    if tau == 0:
        tauLap=None
    else: 
        tauLap=tau*Lap

    scalar_shape = (nx, ny)
    scalar_dof   = nx*ny

    u = np.zeros((nx, ny))
    v = np.zeros((nx, ny))
    p = np.zeros((nx, ny))

    # curl_data = []
    velocity_data = []
    pressure_data = []
    saved_steps = [] 

    total_assemble_time = 0.0
    total_solve_time = 0.0
    total_linesearch_time = 0.0
    total_newton_iters = 0

    cur_time = 0.0
    tol_R = 1e-8
    tol_dw = 1e-9
    max_iter = 7

    gmres_tol = 1e-4
    gmres_maxiter = 5000

    forcing_kwargs = forcing_kwargs or {}

    for k in range(nt):
        cur_time += dt

        u_vec = u.ravel()
        v_vec = v.ravel()
        p_vec = p.ravel()
        un_vec = u_vec.copy()
        vn_vec = v_vec.copy()

        if forcing_fun is None:
            Fx_vec = np.zeros_like(u_vec)
            Fy_vec = np.zeros_like(v_vec)
        else:
            F = forcing_fun(cur_time, X, Y, **forcing_kwargs)
            Fx_vec = F[...,0].ravel()
            Fy_vec = F[...,1].ravel()

        newton_converged = False
        for it in range(max_iter):
            C = build_convective_op(u_vec, v_vec, Dx, Dy)
            R = get_R(u_vec, v_vec, p_vec, Dx, Dy, A, C, un_vec, vn_vec, Fx_vec, Fy_vec, dt, tauLap)
            dRdw = get_dRdw(u_vec, v_vec, A, Dx, Dy, C, tauLap)

            # dRdw, R = apply_pressure_anchor(dRdw, R)
            dRdw, R = augment_kkt_mean_zero_pressure(dRdw, R, p_vec, scalar_dof)
            t0 = time.perf_counter()
            if solver == "direct":
                dw = sp.linalg.spsolve(dRdw, R)
            elif solver == "gmres" or solver == "pgmres":
                gmres_its = 0
                def _cb(rk):
                    nonlocal gmres_its
                    gmres_its += 1

                if solver == "pgmres":
                    M, meta = build_field_split_preconditioner_uv_pmean0(dRdw, Nu=scalar_dof, Nv=scalar_dof, Np=scalar_dof, vel_drop_tol=1e-4, vel_fill_factor=10, p_solver="splu")
                    # M = build_gmres_preconditioner_ilut(dRdw, drop_tol=1e-4, fill_factor=10.0, equil=True)
                    dw, info = sp.linalg.gmres(dRdw, R, M=M, rtol=gmres_tol, callback=_cb, maxiter=gmres_maxiter)
                else:
                    dw, info = sp.linalg.gmres(dRdw, R, rtol=gmres_tol, callback=_cb)
                if info != 0:
                    t1 = time.perf_counter()
                    raise RuntimeError(f"GMRES did not converge within the allowed iterations. info={info}, gmres_its={gmres_its}, gmres_time taken: {t1 - t0:.4f} sec")
            t1 = time.perf_counter()
            total_solve_time += (t1 - t0)
            
            u_vec -= dw[:scalar_dof]
            v_vec -= dw[scalar_dof:2*scalar_dof]
            p_vec -= dw[2*scalar_dof:3*scalar_dof]

            norm_R=np.linalg.norm(R); norm_dw=np.linalg.norm(dw)

            if verbose:
                if solver == "gmres" or solver == "pgmres":
                    print(f"[FOM] {solver} step {k+1}, iter {it}: ||R|| = {norm_R:.3e}, ||dw|| = {norm_dw:.3e}, gmres_its = {gmres_its}, time = {t1 - t0:.4f} sec")
                else:
                    print(f"[FOM] {solver} step {k+1}, iter {it}: ||R|| = {norm_R:.3e}, ||dw|| = {norm_dw:.3e}, time = {t1 - t0:.4f} sec")
            
            if norm_R < tol_R or norm_dw < tol_dw:
                newton_converged = True
                u = u_vec.reshape(scalar_shape)
                v = v_vec.reshape(scalar_shape)
                p = p_vec.reshape(scalar_shape)
                break

        if not newton_converged:
            print(f"[FOM] step {k+1}: Newton did not converge after {max_iter} iterations")
        else:
            print(f"[FOM] step {k+1}: Converged after {it+1} iterations")

        total_assemble_time += 0.0
        total_linesearch_time += 0.0
        total_newton_iters += (it+1)

        if (k % save_every) == 0:
            vel_field = np.concatenate((u[...,None], v[...,None]), axis=-1)
            velocity_data.append(vel_field.copy())
            pressure_data.append(p.copy())
            saved_steps.append(k+1) 

        if (k+1) > 50 and ((k+1) % 10) == 0:
            data_dict={
                "velocity_data":velocity_data,
                "pressure_data":pressure_data,
                "saved_steps":saved_steps,
                "step": k+1,
                }
            os.makedirs(check_point_path, exist_ok=True)

            latest  = os.path.join(check_point_path, "check_point_latest.pkl")
            backup  = os.path.join(check_point_path, "check_point_backup.pkl")
            tmpfile = os.path.join(check_point_path, ".check_point_tmp.pkl")

            with open(tmpfile, "wb") as f:
                pickle.dump(data_dict, f, protocol=pickle.HIGHEST_PROTOCOL)

            if os.path.exists(latest):
                os.replace(latest, backup)

            os.replace(tmpfile, latest)

            print(f"Iteration {k+1}: checkpoint updated -> {latest} (backup kept)")

    time_breakdown = {
        "assemble": total_assemble_time,
        "solve": total_solve_time,
        "linesearch": total_linesearch_time,
    }

    return velocity_data, pressure_data, saved_steps, total_newton_iters, time_breakdown


# -----------------------------
# Animation utility
# -----------------------------
def partial_derivative_x(field, dx):
    diff = np.zeros_like(field)
    diff[:, :] =  (np.roll(field, -1, axis=0) - np.roll(field, 1, axis=0)) / (2 * dx)
    return diff

def partial_derivative_y(field, dy):
    diff = np.zeros_like(field)
    diff[:, :] =  (np.roll(field, -1, axis=1) - np.roll(field, 1, axis=1)) / (2 * dy)
    return diff

def curl_2d(vector_field, dx, dy):
    curl_applied = (
            partial_derivative_x(vector_field[..., 1], dx)-
            partial_derivative_y(vector_field[..., 0], dy))
    return curl_applied

def save_animation(
    *,
    X: np.ndarray,
    Y: np.ndarray,
    vel_saved: np.ndarray,    # (Ns, nx, ny, 2)
    saved_steps: np.ndarray,  # (Ns,) e.g. [0, save_every, 2*save_every, ...]
    dt: float,
    Lx: float,
    Ly: float,
    dx: float,
    dy: float,
    out_path: str,
) -> None:

    velocity_data = np.asarray(vel_saved)
    steps = np.asarray(saved_steps)

    Ns = velocity_data.shape[0]

    curl_data = np.array([curl_2d(v, dx, dy) for v in velocity_data])

    vmax=np.abs(np.max(curl_data,axis=(1,2)))
    vmin=np.abs(np.min(curl_data,axis=(1,2)))
    vmax=np.maximum(vmax,vmin)
    vmin=-1*vmax

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(5, 5), dpi=160)

    cmap = cmr.redshift
    levels = 100

    # # --- (1) Create the colorbar once using ScalarMappable ---
    # norm = mpl.colors.Normalize(vmin=vmin[0], vmax=vmax[0])
    # sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    # sm.set_array([])  # Dummy array for the colorbar
    # cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    # cbar.set_label("Vorticity", fontsize=10)

    # --- (2) Draw the initial frame ---
    cf0 = ax.contourf(X, Y, curl_data[0], cmap=cmap, levels=levels, vmin=vmin[0], vmax=vmax[0])
    qv0 = None
    if np.linalg.norm(velocity_data[0]) > 1e-8:
        qv0 = ax.quiver(X, Y, velocity_data[0][...,0], velocity_data[0][...,1], color="dimgray")

    state = {"cf": cf0, "qv": qv0}

    def update(frame):
        # Remove the previous contour/quiver
        state["cf"].remove()
        if state["qv"] is not None:
            state["qv"].remove()
            state["qv"] = None

        # New contour
        cf_new = ax.contourf(
            X, Y, curl_data[frame],
            cmap=cmap, levels=levels,
            vmin=vmin[frame], vmax=vmax[frame]
        )

        # New quiver
        if np.linalg.norm(velocity_data[frame]) > 1e-8:
            state["qv"] = ax.quiver(
                X, Y,
                velocity_data[frame][...,0],
                velocity_data[frame][...,1],
                color="dimgray",
            )

        ax.set_title(f"Time Step {steps[frame]+1}")

        ax.set_xlim(0, Lx)
        ax.set_ylim(0, Ly)
        ax.set_aspect("equal", adjustable="box")

        # # --- (3) Update the colorbar scale/ticks (the key step) ---
        # sm.set_clim(vmin[frame], vmax[frame])   # Change the scale
        # cbar.update_normal(sm)                  # Apply the change to the colorbar
        # cbar.update_ticks()                     

        state["cf"] = cf_new
        return []
    
    if steps.shape[0] < 2:
        step_stride = 1
    else:
        step_stride = int(steps[1] - steps[0])
    dt_eff = dt * step_stride
    interval_ms = dt_eff * 1e3
    fps = max(int(round(1.0 / dt_eff)), 1)

    ani = animation.FuncAnimation(
        fig,
        update,
        frames=Ns,
        interval=interval_ms, # milliseconds
        blit=False  # Important: blitting is unreliable with contourf
    )

    ani.save(out_path, writer="ffmpeg", fps=fps)

    plt.close(fig)
    plt.style.use("default")

    print(
    f"[SAVE] animation written to {out_path} "
    f"(dt_eff={dt_eff:.3e}, fps={fps})")

def save_pressure_animation(
    *,
    X: np.ndarray,
    Y: np.ndarray,
    p_saved: np.ndarray,        # (Ns, nx, ny)
    saved_steps: np.ndarray,    # (Ns,)
    dt: float,
    Lx: float,
    Ly: float,
    out_path: str,
    levels: int = 100,
    cmap: str = "coolwarm",     # diverging cmap
    p_percentile: float = 100.0,# default: full range (global mode only)
    cbar_label: str = "Pressure",
    scale_mode: str = "per_frame",      # "global" or "per_frame"
) -> None:
    
    pressure_data = np.asarray(p_saved)
    steps = np.asarray(saved_steps)

    assert pressure_data.ndim == 3, "p_saved must be (Ns, nx, ny)"
    assert steps.ndim == 1 and steps.shape[0] == pressure_data.shape[0]

    Ns = pressure_data.shape[0]

    # --- NEW: choose scaling ---
    if scale_mode == "per_frame":
        vmax_t = np.max(np.abs(pressure_data), axis=(1, 2))  # (Ns,)
        vmax_t = np.maximum(vmax_t, 1e-14)                   # safety
        vmin_t = -vmax_t

        # placeholders (used only for print)
        vmin, vmax = float(vmin_t[0]), float(vmax_t[0])

    elif scale_mode == "global":
        # --- fixed symmetric scale so that 0 is centered ---
        if p_percentile >= 100.0:
            p_abs = float(np.max(np.abs(pressure_data)))
        else:
            p_abs = float(np.percentile(np.abs(pressure_data), p_percentile))

        if not np.isfinite(p_abs) or p_abs <= 0.0:
            p_abs = 1.0

        vmin, vmax = -p_abs, +p_abs
    else:
        raise ValueError("scale_mode must be 'global' or 'per_frame'")

    plt.style.use("default")
    fig, ax = plt.subplots(figsize=(6, 5), dpi=160)

    # --- colorbar: create once using ScalarMappable (global mode recommended) ---
    if scale_mode == "global":
        norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])  # dummy for colorbar
        cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(cbar_label, fontsize=10)
        p_abs = float(vmax)  # since symmetric
        cbar.set_ticks([-p_abs, -0.5 * p_abs, 0.0, 0.5 * p_abs, p_abs])
        cbar.ax.tick_params(labelsize=8)

    # --- initial frame ---
    if scale_mode == "per_frame":
        cf0 = ax.contourf(
            X, Y, pressure_data[0],
            cmap=cmap, levels=levels,
            vmin=float(vmin_t[0]), vmax=float(vmax_t[0])
        )
    else:
        cf0 = ax.contourf(
            X, Y, pressure_data[0],
            cmap=cmap, levels=levels,
            vmin=vmin, vmax=vmax
        )

    state = {"cf": cf0}

    def update(frame: int):
        # remove previous contour
        state["cf"].remove()

        # draw new contour
        if scale_mode == "per_frame":
            cf_new = ax.contourf(
                X, Y, pressure_data[frame],
                cmap=cmap, levels=levels,
                vmin=float(vmin_t[frame]), vmax=float(vmax_t[frame])
            )
        else:
            cf_new = ax.contourf(
                X, Y, pressure_data[frame],
                cmap=cmap, levels=levels,
                vmin=vmin, vmax=vmax
            )

        ax.set_title(f"Pressure | Time Step {steps[frame] + 1}")
        ax.set_xlim(0, Lx)
        ax.set_ylim(0, Ly)
        ax.set_aspect("equal", adjustable="box")

        state["cf"] = cf_new
        return []

    step_stride = int(steps[1] - steps[0]) if Ns > 1 else 1
    dt_eff = float(dt) * step_stride
    interval_ms = dt_eff * 1e3
    fps = max(int(round(1.0 / dt_eff)), 1)

    ani = animation.FuncAnimation(
        fig,
        update,
        frames=Ns,
        interval=interval_ms,
        blit=False
    )

    ani.save(out_path, writer="ffmpeg", fps=fps)

    plt.close(fig)
    plt.style.use("default")

    if scale_mode == "per_frame":
        print(
            f"[SAVE] pressure animation written to {out_path} "
            f"(dt_eff={dt_eff:.3e}, fps={fps}, scale_mode=per_frame)"
        )
    else:
        print(
            f"[SAVE] pressure animation written to {out_path} "
            f"(dt_eff={dt_eff:.3e}, fps={fps}, vmin={vmin:.3e}, vmax={vmax:.3e}, scale_mode=global)"
        )

def save_uvpw_animation(
    *,
    X: np.ndarray,
    Y: np.ndarray,
    vel_saved: np.ndarray,    # (Ns, nx, ny, 2)
    p_saved: np.ndarray,      # (Ns, nx, ny)
    saved_steps: np.ndarray,  # (Ns,)
    dt: float,
    Lx: float,
    Ly: float,
    dx: float,
    dy: float,
    out_path: str,
):
    velocity_data = np.asarray(vel_saved)
    pressure_data = np.asarray(p_saved)
    steps = np.asarray(saved_steps)

    Ns = velocity_data.shape[0]

    u_data = velocity_data[..., 0]
    v_data = velocity_data[..., 1]

    # vorticity
    curl_data = np.array([curl_2d(v, dx, dy) for v in velocity_data])

    # global symmetric scaling
    u_abs = np.max(np.abs(u_data))
    v_abs = np.max(np.abs(v_data))
    p_abs = np.max(np.abs(pressure_data))
    w_abs = np.max(np.abs(curl_data))

    u_abs = max(u_abs, 1e-14)
    v_abs = max(v_abs, 1e-14)
    p_abs = max(p_abs, 1e-14)
    w_abs = max(w_abs, 1e-14)

    cmap = "RdBu_r"

    # fig, axes = plt.subplots(2, 2, figsize=(10, 7), dpi=160)
    domain_aspect = Lx / Ly
    fig_width = 10.0
    fig_height = 8.0 / domain_aspect
    fig, axes = plt.subplots(2, 2,figsize=(fig_width, fig_height),dpi=160,constrained_layout=True,)

    ax_u, ax_v, ax_p, ax_w = axes.flat

    # initial plots
    cf_u = ax_u. pcolormesh(X, Y, u_data[0], cmap=cmap, vmin=-u_abs, vmax=u_abs)
    cf_v = ax_v. pcolormesh(X, Y, v_data[0], cmap=cmap, vmin=-v_abs, vmax=v_abs)
    cf_p = ax_p. pcolormesh(X, Y, pressure_data[0], cmap=cmap, vmin=-p_abs, vmax=p_abs)
    cf_w = ax_w. pcolormesh(X, Y, curl_data[0], cmap=cmap, vmin=-w_abs, vmax=w_abs)

    # colorbars (once)
    for cf, ax in [(cf_u, ax_u),(cf_v, ax_v),(cf_p, ax_p), (cf_w, ax_w),]:
        cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1e"))
        cbar.ax.tick_params(labelsize=7)

    # titles
    ax_u.set_title("u")
    ax_v.set_title("v")
    ax_p.set_title("p")
    ax_w.set_title("vorticity")

    state = {"cf_u": cf_u, "cf_v": cf_v, "cf_p": cf_p, "cf_w": cf_w}

    def update(frame):
        # remove old contours
        for key in state:
            state[key].remove()

        # draw new
        cf_u = ax_u. pcolormesh(X, Y, u_data[frame], cmap=cmap, vmin=-u_abs, vmax=u_abs)
        cf_v = ax_v. pcolormesh(X, Y, v_data[frame], cmap=cmap, vmin=-v_abs, vmax=v_abs)
        cf_p = ax_p. pcolormesh(X, Y, pressure_data[frame], cmap=cmap, vmin=-p_abs, vmax=p_abs)
        cf_w = ax_w. pcolormesh(X, Y, curl_data[frame], cmap=cmap, vmin=-w_abs, vmax=w_abs)

        # update state
        state["cf_u"] = cf_u
        state["cf_v"] = cf_v
        state["cf_p"] = cf_p
        state["cf_w"] = cf_w

        current_time = steps[frame] * dt
        fig.suptitle(f"time = {current_time:.4f}", fontsize=12)

        for ax in axes.flat:
            ax.set_xlim(0, Lx)
            ax.set_ylim(0, Ly)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks(np.arange(0, int(Lx) + 1, 1))
            ax.set_yticks(np.arange(0, int(Ly) + 1, 1))

        return []

    # timing
    if Ns < 2:
        step_stride = 1
    else:
        step_stride = int(steps[1] - steps[0])

    dt_eff = dt * step_stride
    interval_ms = dt_eff * 1e3
    fps = max(int(round(1.0 / dt_eff)), 1)

    ani = animation.FuncAnimation(
        fig,
        update,
        frames=Ns,
        interval=interval_ms,
        blit=False,
    )

    ani.save(out_path, writer="ffmpeg", fps=fps)

    plt.close(fig)

    print(f"[SAVE] animation written to {out_path} (dt_eff={dt_eff:.3e}, fps={fps})")

# Utility: divergence function for summary
def divergence(u: np.ndarray, v: np.ndarray, *, dx: float, dy: float) -> np.ndarray:
    """
    Compute div(u) = du/dx + dv/dy using 2nd-order central differences.
    Periodic boundary assumed.
    """
    dudx = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2.0 * dx)
    dvdy = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2.0 * dy)
    return dudx + dvdy

# -----------------------------
# Case runner (used by parallel driver)
# -----------------------------
def run_fom_case(
    *,
    angles_deg = None,   # (9,) degrees
    sparsity = None,     # (nsub,) 0/1 or bool
    jitter = None,       # (nsub,2) (dx,dy) per sid
    forces = None,
    out_dir: str,
    config: dict,
) -> dict:
    """
    Run one FOM case and write out_dir/snapshots.npz.
    Returns a small JSON-serializable summary.
    """

    # ---- unpack config (preserving the original style) ----
    nx = int(config["nx"])
    ny = int(config["ny"])
    Lx = float(config["Lx"])
    Ly = float(config["Ly"])
    nt = int(config["nt"])
    dt = float(config["dt"])
    nu = float(config["nu"])
    tau = float(config["tau"])
    save_every = int(config.get("save_every", 1))
    solver = config.get("solver", "direct") 
    verbose = config.get("verbose", False)
    check_point_path = config.get("check_point_path", None)

    nsub_x = int(config["nsub_x"])
    nsub_y = int(config["nsub_y"])

    # forcing options (use the original forcing_function_grid unchanged)
    center_box = tuple(config.get("center_box", (0.4, 0.6, 0.4, 0.6)))
    smooth = config.get("smooth", ("gaussian", 0.06))  # None / ("cosine", w) / ("gaussian", sigma)
    # center_box = tuple(config.get("center_box", (0.0, 1.0, 0.0, 1.0)))
    # smooth = config.get("smooth", ("sin2", 0.0))  # None / ("cosine", w) / ("gaussian", sigma)
    apply_time_decay = bool(config.get("apply_time_decay", True))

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

    os.makedirs(out_dir, exist_ok=True)

    # ---- run simulation (call the original run_fom_simulation) ----
    t0 = time.perf_counter()
    vel_list, pres_list, saved_steps, total_newton_iters, time_breakdown  = run_fom_simulation(
        nx=nx, ny=ny, Lx=Lx, Ly=Ly,
        nt=nt, dt=dt, nu=nu,
        tau=tau,
        forcing_fun=forcing_fun,
        forcing_kwargs=forcing_kwargs,
        verbose=verbose,
        save_every=save_every,
        solver=solver,
        check_point_path=check_point_path)
    t1 = time.perf_counter()
    wall_s = float(t1 - t0)

    # ---- pack & save npz (save u,v,p for each case) ----
    # vel_list: list of (nx,ny,2)
    # pres_list: list of (nx,ny)
    vel = np.asarray(vel_list)          # (Ns, nx, ny, 2)
    pres = np.asarray(pres_list)        # (Ns, nx, ny)
    steps = np.asarray(saved_steps)       # (Ns,)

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

    for v in vel_list:
        divu = divergence(v[..., 0], v[..., 1], dx=Lx/(nx-1), dy=Ly/(ny-1))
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
        "total_newton_iters": int(total_newton_iters),
        "num_snaps": int(vel.shape[0]),
        "save_every": save_every,
        "nt": nt,
        "nx": nx,
        "ny": ny,
        "dt": dt,
        "nu": nu,
        "u_max": float(np.max(np.abs(vel[..., 0]))),
        "v_max": float(np.max(np.abs(vel[..., 1]))),
        "p_mean": float(np.mean(pres)),
        "div_l2_mean": float(div_l2_arr.mean()),
        "div_l2_max":  float(div_l2_arr.max()),
        "div_linf_max": float(div_linf_arr.max()),
    }

    if bool(config.get("make_animation", False)):
        # Construct X,Y,dx,dy consistently for saving/plotting
        x = np.linspace(0, Lx, nx)
        y = np.linspace(0, Ly, ny)
        X, Y = np.meshgrid(x, y, indexing="ij")

        dx = Lx / (nx - 1)
        dy = Ly / (ny - 1)

        # save_animation(
        #     X=X, Y=Y,
        #     vel_saved=vel,         # (Ns,nx,ny,2) saved velocity
        #     saved_steps=steps,     # (Ns,) saved original timesteps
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
        #     p_percentile= 100.0, # default: full range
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