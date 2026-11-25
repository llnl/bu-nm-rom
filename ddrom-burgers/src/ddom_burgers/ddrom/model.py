"""Direct local Gauss-Newton assembly for the Burgers DD-ROM.

The model composes an approved :class:`BurgersDDFOMModel`, reusing its
boundary-independent local Burgers operator and immutable coupling plans.  A
reduced residual Jacobian is never materialized: transient ``A_st`` blocks are
formed for one target subdomain during the normal-matrix phase and released
before the next target is evaluated.  The preceding residual-gradient phase
stores only exact decoder Jacobians and packed fixed local-operator data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numbers
import time
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from numba import njit
from scipy.linalg.blas import dsyrk
import scipy.sparse as sp

from ..api import (
    AllocatingJacobianManifold,
    Float64Matrix,
    Float64Vector,
    LocalManifold,
    NormalMatrixFormat,
    NormalMatrixPhaseEvaluation,
    ReducedResidualGradientEvaluation,
    SymmetricBlockMatrix,
)
from ..ddfom.coupling import SubdomainCrossPlan
from ..ddfom.model import BurgersDDFOMModel
from ..grid import CellCenteredGrid
from ..indexing import (
    DDStateLayout,
    FieldName,
    ReducedLayout,
    StateLayout,
    SubdomainLayout,
)
from ..metadata import stable_json_hash
from ..operators import BurgersCrossOperator
from . import assembly as ddrom_assembly
from .assembly import (
    NormalEquationBlockPlan,
    PhysicalAdjointPlan,
    accumulate_dense_normal_block,
    accumulate_packed_physical_adjoint,
    assemble_direct_reduced_jacobian_block,
    build_local_reduced_jacobian_block,
    build_normal_equation_block_plan,
    build_physical_adjoint_plan,
    finalize_sparse_normal_matrix,
)
from .coupling import (
    ReducedTargetCrossPlan,
    build_reduced_cross_plans,
    gather_reduced_subdomain_cross_uv_into,
    materialize_reduced_cross_tangents_from_cached_jacobians,
)
from .manifolds import IdentityManifold, NonlinearDecoderManifold


LocalReducedBlock = npt.NDArray[np.float64] | sp.csr_matrix
FullDecoderJacobian = Float64Matrix | sp.csr_matrix


def _positive_integer(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _finite_time_arguments(*, t_new: float, dt: float) -> tuple[float, float]:
    resolved_time = float(t_new)
    resolved_dt = float(dt)
    if not math.isfinite(resolved_time):
        raise ValueError("t_new must be finite")
    if not math.isfinite(resolved_dt) or resolved_dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    return resolved_time, resolved_dt


def _normal_matrix_format(value: object) -> NormalMatrixFormat:
    if not isinstance(value, str) or value not in (
        "dense",
        "csc",
        "csr",
        "csc_lower",
        "symmetric_blocks",
    ):
        raise ValueError(
            "matrix_format must be 'dense', 'csc', 'csr', 'csc_lower', or "
            "'symmetric_blocks', "
            f"got {value!r}"
        )
    return cast(NormalMatrixFormat, value)


def _decode_full_sources(
    reduced_state: Float64Vector,
    decoded_state: Float64Vector,
    *,
    reduced_layout: ReducedLayout,
    state_layout: DDStateLayout,
    manifold: LocalManifold,
    field: FieldName,
    nonlinear_batch_workspace: _NonlinearDecoderBatchWorkspace | None,
) -> tuple[FullDecoderJacobian, ...]:
    """Decode every source and cache exact full Jacobians for one assembly.

    Nonlinear decoders operate on fixed-size source chunks.  Allocating POD and
    identity manifolds retain their scalar source behavior.
    """

    if isinstance(manifold, NonlinearDecoderManifold):
        if nonlinear_batch_workspace is None:
            raise RuntimeError(
                f"{field} nonlinear decoder workspace is not initialized"
            )
        if len(nonlinear_batch_workspace.jacobians) != reduced_layout.nsub:
            raise RuntimeError(
                f"{field} nonlinear decoder Jacobian workspace has invalid size"
            )
        chunk_size = nonlinear_batch_workspace.chunk_size
        for chunk_start in range(0, reduced_layout.nsub, chunk_size):
            chunk_stop = min(
                chunk_start + chunk_size,
                reduced_layout.nsub,
            )
            active_count = chunk_stop - chunk_start
            for local_source, source_sid in enumerate(
                range(chunk_start, chunk_stop)
            ):
                reduced_slice = reduced_layout.local_slice(field, source_sid)
                nonlinear_batch_workspace.latent_batch[:, local_source] = (
                    reduced_state[reduced_slice]
                )

            # GEMM evaluates the full fixed-capacity latent buffer.  It is
            # zero-initialized once, so inactive final-chunk columns remain
            # finite; only the leading decoded/Jacobian rows are consumed.
            manifold.decode_and_jacobian_batch_into(
                nonlinear_batch_workspace.latent_batch,
                nonlinear_batch_workspace.decoded_batch[:active_count, :],
                nonlinear_batch_workspace.jacobian_backing[
                    chunk_start:chunk_stop,
                    :,
                    :,
                ],
                nonlinear_batch_workspace.hidden_work,
                nonlinear_batch_workspace.derivative_work,
                nonlinear_batch_workspace.decoded_row_work,
                nonlinear_batch_workspace.jacobian_row_work,
            )

            for local_source, source_sid in enumerate(
                range(chunk_start, chunk_stop)
            ):
                decoded_slice = (
                    state_layout.u_slice(source_sid)
                    if field == "u"
                    else state_layout.v_slice(source_sid)
                )
                decoded_state[decoded_slice] = (
                    nonlinear_batch_workspace.decoded_batch[local_source]
                )
        return nonlinear_batch_workspace.jacobians

    if not isinstance(manifold, AllocatingJacobianManifold):
        raise TypeError(
            f"{field}_manifold must provide decode_and_jacobian when it is "
            "not NonlinearDecoderManifold"
        )
    jacobians: list[FullDecoderJacobian] = []
    for source_sid in range(reduced_layout.nsub):
        reduced_slice = reduced_layout.local_slice(field, source_sid)
        values, jacobian = manifold.decode_and_jacobian(
            reduced_state[reduced_slice],
        )
        decoded_slice = (
            state_layout.u_slice(source_sid)
            if field == "u"
            else state_layout.v_slice(source_sid)
        )
        decoded_state[decoded_slice] = values
        _validate_full_decoder_jacobian(
            jacobian,
            expected_shape=(
                decoded_slice.stop - decoded_slice.start,
                reduced_slice.stop - reduced_slice.start,
            ),
            field=field,
            source_sid=source_sid,
        )
        jacobians.append(jacobian)

    return tuple(jacobians)


def _validate_full_decoder_jacobian(
    jacobian: object,
    *,
    expected_shape: tuple[int, int],
    field: FieldName,
    source_sid: int,
) -> None:
    """Validate an exact dense or canonical-CSR decoder Jacobian in place."""

    label = f"{field} decoder Jacobian {source_sid}"
    if isinstance(jacobian, np.ndarray):
        if jacobian.ndim != 2 or jacobian.shape != expected_shape:
            raise ValueError(
                f"{label} must have shape {expected_shape}, "
                f"got {jacobian.shape}"
            )
        if jacobian.dtype != np.dtype(np.float64):
            raise TypeError(f"{label} must have float64 dtype")
        if not jacobian.flags.c_contiguous:
            raise ValueError(f"{label} must be C-contiguous")
        return
    if not isinstance(jacobian, sp.csr_matrix):
        raise TypeError(
            f"{label} must be a NumPy array or scipy.sparse.csr_matrix"
        )
    if jacobian.shape != expected_shape:
        raise ValueError(
            f"{label} must have shape {expected_shape}, got {jacobian.shape}"
        )
    if jacobian.dtype != np.dtype(np.float64):
        raise TypeError(f"{label} must have float64 dtype")
    if not jacobian.has_canonical_format or not jacobian.has_sorted_indices:
        raise ValueError(f"{label} must use canonical sorted CSR storage")
    for array_name, array in (
        ("data", jacobian.data),
        ("indices", jacobian.indices),
        ("indptr", jacobian.indptr),
    ):
        if not array.flags.c_contiguous:
            raise ValueError(f"{label} CSR {array_name} must be C-contiguous")


def _apply_decoder_jacobian_transpose(
    jacobian: FullDecoderJacobian,
    physical_adjoint: Float64Vector,
    *,
    out: Float64Vector,
) -> None:
    """Apply one exact cached decoder Jacobian to a physical adjoint."""

    if isinstance(jacobian, np.ndarray):
        np.matmul(jacobian.T, physical_adjoint, out=out)
        return
    raw = jacobian.T @ physical_adjoint
    out[:] = raw.toarray().reshape(-1) if sp.issparse(raw) else raw


@njit(cache=False, fastmath=False, parallel=False)
def _gather_dense_rows_into(
    source: Float64Matrix,
    row_positions: npt.NDArray[np.int64],
    out: Float64Matrix,
) -> None:
    """Copy selected dense rows in canonical row-major order."""

    for output_row in range(row_positions.size):
        source_row = row_positions[output_row]
        for column in range(source.shape[1]):
            out[output_row, column] = source[source_row, column]


def _dense_normal_block(
    left: LocalReducedBlock,
    right: LocalReducedBlock,
    *,
    full_self_product: bool,
    t_row_positions: npt.NDArray[np.int64] | None,
    q_row_positions: npt.NDArray[np.int64] | None,
    selected_left_out: Float64Matrix,
    selected_right_out: Float64Matrix,
    symmetric_out: Float64Matrix,
    out: Float64Matrix,
) -> npt.NDArray[np.float64]:
    if t_row_positions is None:
        selected_left = left
    elif isinstance(left, np.ndarray):
        selected_left = selected_left_out[: t_row_positions.size, :]
        _gather_dense_rows_into(left, t_row_positions, selected_left)
    else:
        selected_left = left[t_row_positions, :]
    if q_row_positions is None:
        selected_right = right
    elif isinstance(right, np.ndarray):
        selected_right = selected_right_out[: q_row_positions.size, :]
        _gather_dense_rows_into(right, q_row_positions, selected_right)
    else:
        selected_right = right[q_row_positions, :]
    if (
        isinstance(selected_left, np.ndarray)
        and isinstance(selected_right, np.ndarray)
    ):
        if full_self_product:
            symmetric_result = dsyrk(
                alpha=1.0,
                a=selected_left.T,
                beta=0.0,
                c=symmetric_out,
                lower=0,
                trans=0,
                overwrite_c=1,
            )
            if symmetric_result is not symmetric_out:
                raise RuntimeError(
                    "dense symmetric normal product did not reuse its output"
                )
            _mirror_upper_triangle(symmetric_out)
            return symmetric_out
        np.matmul(selected_left.T, selected_right, out=out)
        return out

    raw = selected_left.T @ selected_right
    out[:] = raw.toarray() if sp.issparse(raw) else raw
    return out


@njit(cache=False, fastmath=False, parallel=False)
def _mirror_upper_triangle(matrix: Float64Matrix) -> None:
    """Complete one symmetric matrix after upper-triangular BLAS assembly."""

    for column in range(matrix.shape[1]):
        for row in range(column + 1, matrix.shape[0]):
            matrix[row, column] = matrix[column, row]


@njit(cache=False, fastmath=False, parallel=False)
def _accumulate_sparse_normal_block_batch(
    block_values: npt.NDArray[np.float64],
    normal_blocks: npt.NDArray[np.float64],
    block_slots: npt.NDArray[np.int64],
) -> None:
    """Scatter one target's C-contiguous blocks in contribution order."""

    block_size = block_values.shape[1]
    for contribution_index in range(block_slots.size):
        block_slot = block_slots[contribution_index]
        for row in range(block_size):
            for column in range(block_size):
                block_values[block_slot, row, column] += normal_blocks[
                    contribution_index,
                    row,
                    column,
                ]


@dataclass(frozen=True)
class _NonlinearDecoderBatchWorkspace:
    """Preallocated float64 buffers for one field's nonlinear decoder."""

    chunk_size: int
    latent_batch: Float64Matrix
    decoded_batch: Float64Matrix
    jacobian_backing: npt.NDArray[np.float64]
    jacobians: tuple[Float64Matrix, ...]
    hidden_work: Float64Matrix
    derivative_work: Float64Matrix
    decoded_row_work: Float64Vector
    jacobian_row_work: Float64Matrix


def _create_nonlinear_decoder_batch_workspace(
    *,
    nsub: int,
    input_size: int,
    latent_size: int,
    hidden_size: int,
    chunk_size: int,
    field: FieldName,
) -> _NonlinearDecoderBatchWorkspace:
    """Allocate one field's batch scratch and contiguous Jacobian cache."""

    resolved_nsub = _positive_integer("nsub", nsub)
    resolved_input_size = _positive_integer("input_size", input_size)
    resolved_latent_size = _positive_integer("latent_size", latent_size)
    resolved_hidden_size = _positive_integer("hidden_size", hidden_size)
    resolved_chunk_size = _positive_integer("chunk_size", chunk_size)

    jacobian_backing = np.empty(
        (resolved_nsub, resolved_input_size, resolved_latent_size),
        dtype=np.float64,
        order="C",
    )
    jacobians = tuple(
        jacobian_backing[source_sid] for source_sid in range(resolved_nsub)
    )
    for source_sid, jacobian in enumerate(jacobians):
        _validate_full_decoder_jacobian(
            jacobian,
            expected_shape=(resolved_input_size, resolved_latent_size),
            field=field,
            source_sid=source_sid,
        )

    return _NonlinearDecoderBatchWorkspace(
        chunk_size=resolved_chunk_size,
        latent_batch=np.zeros(
            (resolved_latent_size, resolved_chunk_size),
            dtype=np.float64,
            order="C",
        ),
        decoded_batch=np.empty(
            (resolved_chunk_size, resolved_input_size),
            dtype=np.float64,
            order="C",
        ),
        jacobian_backing=jacobian_backing,
        jacobians=jacobians,
        hidden_work=np.empty(
            (resolved_hidden_size, resolved_chunk_size),
            dtype=np.float64,
            order="C",
        ),
        derivative_work=np.empty(
            (resolved_hidden_size, resolved_chunk_size),
            dtype=np.float64,
            order="C",
        ),
        decoded_row_work=np.empty(
            resolved_chunk_size,
            dtype=np.float64,
        ),
        jacobian_row_work=np.empty(
            (resolved_chunk_size, resolved_latent_size),
            dtype=np.float64,
            order="C",
        ),
    )


@dataclass(frozen=True)
class _SequentialAssemblyWorkspace:
    """Reusable buffers for the model's deliberately sequential target loop."""

    decoder_chunk_size: int
    u_decoder_batch: _NonlinearDecoderBatchWorkspace | None
    v_decoder_batch: _NonlinearDecoderBatchWorkspace | None
    u_cross: Float64Vector
    v_cross: Float64Vector
    physical_adjoints: npt.NDArray[np.float64]
    physical_adjoint_scratch: Float64Vector
    full_local_blocks: tuple[Float64Matrix, ...]
    compact_local_blocks: tuple[Float64Matrix, ...]
    selected_left: Float64Matrix
    selected_right: Float64Matrix
    symmetric_normal_block: Float64Matrix
    normal_block: Float64Matrix
    sparse_normal_blocks: npt.NDArray[np.float64]
    target_sparse_normal_block_slots: tuple[
        npt.NDArray[np.int64],
        ...,
    ]


def _create_sequential_assembly_workspace(
    plan: NormalEquationBlockPlan,
    *,
    cross_size: int,
    rank_u: int,
    rank_v: int,
    physical_adjoint_scratch_size: int | None = None,
    u_nonlinear_hidden_size: int | None = None,
    v_nonlinear_hidden_size: int | None = None,
) -> _SequentialAssemblyWorkspace:
    block_size = rank_u + rank_v
    support_sequences = plan.target_source_residual_rows
    max_full_count = max(
        sum(rows is None for rows in supports)
        for supports in support_sequences
    )
    max_compact_count = max(
        sum(rows is not None for rows in supports)
        for supports in support_sequences
    )
    compact_sizes = [
        int(rows.size)
        for supports in support_sequences
        for rows in supports
        if rows is not None
    ]
    max_compact_rows = max(compact_sizes, default=1)
    intersection_sizes = [
        int(positions.size)
        for contributions in plan.target_normal_contributions
        for contribution in contributions
        for positions in (
            contribution.t_row_positions,
            contribution.q_row_positions,
        )
        if positions is not None
    ]
    max_intersection_rows = max(intersection_sizes, default=1)
    target_sparse_normal_block_slots: list[npt.NDArray[np.int64]] = []
    max_sparse_normal_block_count = 1
    for supports, contributions in zip(
        support_sequences,
        plan.target_normal_contributions,
        strict=True,
    ):
        all_block_slots = [
            contribution.block_slot for contribution in contributions
        ]
        if len(set(all_block_slots)) != len(all_block_slots):
            raise ValueError(
                "one target's normal contributions must have unique block slots"
            )
        batched_block_slots = np.asarray(
            [
                contribution.block_slot
                for contribution in contributions
                if not (
                    contribution.source_t_index
                    == contribution.source_q_index
                    and supports[contribution.source_t_index] is None
                )
            ],
            dtype=np.int64,
        )
        batched_block_slots.setflags(write=False)
        target_sparse_normal_block_slots.append(batched_block_slots)
        max_sparse_normal_block_count = max(
            max_sparse_normal_block_count,
            batched_block_slots.size,
        )
    if physical_adjoint_scratch_size is None:
        physical_adjoint_scratch_size = 1
    physical_adjoint_scratch_size = _positive_integer(
        "physical_adjoint_scratch_size",
        physical_adjoint_scratch_size,
    )

    decoder_input_size = plan.local_residual_size // 2
    decoder_chunk_size = int(round(math.sqrt(plan.nsub)))
    if u_nonlinear_hidden_size is None:
        u_decoder_batch = None
    else:
        u_decoder_batch = _create_nonlinear_decoder_batch_workspace(
            nsub=plan.nsub,
            input_size=decoder_input_size,
            latent_size=rank_u,
            hidden_size=u_nonlinear_hidden_size,
            chunk_size=decoder_chunk_size,
            field="u",
        )

    if v_nonlinear_hidden_size is None:
        v_decoder_batch = None
    else:
        v_decoder_batch = _create_nonlinear_decoder_batch_workspace(
            nsub=plan.nsub,
            input_size=decoder_input_size,
            latent_size=rank_v,
            hidden_size=v_nonlinear_hidden_size,
            chunk_size=decoder_chunk_size,
            field="v",
        )

    return _SequentialAssemblyWorkspace(
        decoder_chunk_size=decoder_chunk_size,
        u_decoder_batch=u_decoder_batch,
        v_decoder_batch=v_decoder_batch,
        u_cross=np.empty(cross_size, dtype=np.float64),
        v_cross=np.empty(cross_size, dtype=np.float64),
        physical_adjoints=np.empty(
            (2, plan.nsub, plan.local_residual_size // 2),
            dtype=np.float64,
        ),
        physical_adjoint_scratch=np.empty(
            physical_adjoint_scratch_size,
            dtype=np.float64,
        ),
        full_local_blocks=tuple(
            np.empty(
                (plan.local_residual_size, block_size),
                dtype=np.float64,
            )
            for _ in range(max_full_count)
        ),
        compact_local_blocks=tuple(
            np.empty((max_compact_rows, block_size), dtype=np.float64)
            for _ in range(max_compact_count)
        ),
        selected_left=np.empty(
            (max_intersection_rows, block_size),
            dtype=np.float64,
        ),
        selected_right=np.empty(
            (max_intersection_rows, block_size),
            dtype=np.float64,
        ),
        symmetric_normal_block=np.empty(
            (block_size, block_size),
            dtype=np.float64,
            order="F",
        ),
        normal_block=np.empty((block_size, block_size), dtype=np.float64),
        sparse_normal_blocks=np.empty(
            (max_sparse_normal_block_count, block_size, block_size),
            dtype=np.float64,
            order="C",
        ),
        target_sparse_normal_block_slots=tuple(
            target_sparse_normal_block_slots
        ),
    )


@dataclass
class DDROMLinearizationCache:
    """One-use Phase-A data owned by exactly one DD-ROM model instance."""

    model_token: object = field(repr=False)
    generation: int
    consumed: bool
    t_new: float
    dt: float
    u_full_jacobians: tuple[FullDecoderJacobian, ...] = field(repr=False)
    v_full_jacobians: tuple[FullDecoderJacobian, ...] = field(repr=False)
    fixed_uu: Float64Matrix = field(repr=False)
    fixed_uv: Float64Matrix = field(repr=False)
    fixed_vu: Float64Matrix = field(repr=False)
    fixed_vv: Float64Matrix = field(repr=False)
    normal_plan: NormalEquationBlockPlan = field(repr=False)
    normal_plan_hash: str


def _manifold_metadata(manifold: LocalManifold) -> dict[str, object]:
    """Describe protocol-only manifolds without requiring an extra method."""

    manifold_type = type(manifold)
    result: dict[str, object] = {
        "type": f"{manifold_type.__module__}.{manifold_type.__qualname__}",
        "input_size": int(manifold.input_size),
        "latent_size": int(manifold.latent_size),
    }
    canonical_method = getattr(manifold, "to_canonical_dict", None)
    if callable(canonical_method):
        result["mapping"] = canonical_method()
    else:
        result["mapping"] = "LocalManifold_protocol_only"
    return result


@dataclass(frozen=True)
class BurgersDDROMModel:
    """Reduced Burgers model with staged local ``g`` and ``H`` assembly."""

    baseline_model: BurgersDDFOMModel
    u_manifold: LocalManifold
    v_manifold: LocalManifold
    prepare_lower_csc: bool = True

    grid: CellCenteredGrid = field(init=False)
    decomposition: SubdomainLayout = field(init=False)
    state_layout: DDStateLayout = field(init=False)
    canonical_state_layout: StateLayout = field(init=False)
    cross_plans: tuple[SubdomainCrossPlan, ...] = field(init=False)
    local_grid: CellCenteredGrid = field(init=False)
    local_operator: BurgersCrossOperator = field(init=False)
    reduced_layout: ReducedLayout = field(init=False)
    reduced_cross_plans: tuple[ReducedTargetCrossPlan, ...] = field(init=False)
    normal_assembly_plan: NormalEquationBlockPlan = field(init=False)
    _physical_adjoint_plan: PhysicalAdjointPlan = field(
        init=False,
        repr=False,
        compare=False,
    )
    _fixed_data_cache: Float64Vector = field(
        init=False,
        repr=False,
        compare=False,
    )
    _fixed_uu_cache: Float64Matrix = field(
        init=False,
        repr=False,
        compare=False,
    )
    _fixed_uv_cache: Float64Matrix = field(
        init=False,
        repr=False,
        compare=False,
    )
    _fixed_vu_cache: Float64Matrix = field(
        init=False,
        repr=False,
        compare=False,
    )
    _fixed_vv_cache: Float64Matrix = field(
        init=False,
        repr=False,
        compare=False,
    )
    _assembly_workspace: _SequentialAssemblyWorkspace = field(
        init=False,
        repr=False,
        compare=False,
    )
    _a_st_assembly_backend: str = field(
        init=False,
        repr=False,
        compare=False,
    )
    _model_token: object = field(init=False, repr=False, compare=False)
    _cache_generation: int = field(init=False, repr=False, compare=False)
    _baseline_cross_plans_sha256: str = field(
        init=False,
        repr=False,
        compare=False,
    )
    _reduced_cross_plans_sha256: str = field(
        init=False,
        repr=False,
        compare=False,
    )
    _local_operator_sha256: str = field(
        init=False,
        repr=False,
        compare=False,
    )
    _normal_equation_pattern_sha256: str = field(
        init=False,
        repr=False,
        compare=False,
    )
    _reduced_layout_sha256: str = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        baseline = self.baseline_model
        if not isinstance(baseline, BurgersDDFOMModel):
            raise TypeError("baseline_model must be BurgersDDFOMModel")
        if not isinstance(self.u_manifold, LocalManifold):
            raise TypeError("u_manifold must satisfy LocalManifold")
        if not isinstance(self.v_manifold, LocalManifold):
            raise TypeError("v_manifold must satisfy LocalManifold")
        for field_name, manifold in (
            ("u", self.u_manifold),
            ("v", self.v_manifold),
        ):
            if (
                not isinstance(manifold, NonlinearDecoderManifold)
                and not isinstance(manifold, AllocatingJacobianManifold)
            ):
                raise TypeError(
                    f"{field_name}_manifold must be NonlinearDecoderManifold or "
                    "satisfy AllocatingJacobianManifold"
                )
        if not isinstance(self.prepare_lower_csc, bool):
            raise TypeError("prepare_lower_csc must be bool")

        a_st_assembly_backend = (
            ddrom_assembly._resolve_a_st_assembly_backend()
        )

        N_local = baseline.decomposition.N_local
        u_input_size = _positive_integer(
            "u_manifold.input_size", self.u_manifold.input_size
        )
        v_input_size = _positive_integer(
            "v_manifold.input_size", self.v_manifold.input_size
        )
        if u_input_size != N_local:
            raise ValueError(
                "u_manifold.input_size must equal "
                "baseline_model.decomposition.N_local"
            )
        if v_input_size != N_local:
            raise ValueError(
                "v_manifold.input_size must equal "
                "baseline_model.decomposition.N_local"
            )
        r_u = _positive_integer(
            "u_manifold.latent_size", self.u_manifold.latent_size
        )
        r_v = _positive_integer(
            "v_manifold.latent_size", self.v_manifold.latent_size
        )

        reduced_layout = ReducedLayout(
            nsub=baseline.decomposition.nsub,
            r_u=r_u,
            r_v=r_v,
        )
        reduced_cross_plans = build_reduced_cross_plans(
            baseline.cross_plans,
            reduced_layout,
        )
        if len(reduced_cross_plans) != reduced_layout.nsub:
            raise RuntimeError(
                "reduced cross-plan count must equal reduced_layout.nsub"
            )
        if baseline.state_layout.nsub != reduced_layout.nsub:
            raise RuntimeError(
                "full and reduced state layouts must have the same nsub"
            )
        if baseline.local_operator.owned_size != N_local:
            raise RuntimeError(
                "local operator owned size must equal decomposition.N_local"
            )
        for sid, target_plan in enumerate(reduced_cross_plans):
            if target_plan.target_sid != sid:
                raise RuntimeError(
                    "reduced cross plans must be ordered by ascending target sid"
                )
            if target_plan.N_local != N_local:
                raise RuntimeError(
                    "reduced cross-plan owned size must equal decomposition.N_local"
                )
            if target_plan.cross_size != baseline.local_operator.cross_size:
                raise RuntimeError(
                    "reduced cross-plan size must equal local operator cross size"
                )

        normal_plan = build_normal_equation_block_plan(
            reduced_cross_plans,
            reduced_layout,
            baseline.local_operator.jacobian_structure,
            prepare_lower_csc=self.prepare_lower_csc,
        )
        physical_adjoint_plan = build_physical_adjoint_plan(normal_plan)
        structure = baseline.local_operator.jacobian_structure
        packed_shape_uu = (reduced_layout.nsub, structure.uu.nnz)
        packed_shape_uv = (reduced_layout.nsub, structure.uv.nnz)
        packed_shape_vu = (reduced_layout.nsub, structure.vu.nnz)
        packed_shape_vv = (reduced_layout.nsub, structure.vv.nnz)
        fixed_element_counts = (
            math.prod(packed_shape_uu),
            math.prod(packed_shape_uv),
            math.prod(packed_shape_vu),
            math.prod(packed_shape_vv),
        )
        fixed_data_cache = np.empty(
            sum(fixed_element_counts),
            dtype=np.float64,
        )
        fixed_stops = np.cumsum(fixed_element_counts)
        fixed_uu_cache = fixed_data_cache[: fixed_stops[0]].reshape(
            packed_shape_uu
        )
        fixed_uv_cache = fixed_data_cache[
            fixed_stops[0] : fixed_stops[1]
        ].reshape(packed_shape_uv)
        fixed_vu_cache = fixed_data_cache[
            fixed_stops[1] : fixed_stops[2]
        ].reshape(packed_shape_vu)
        fixed_vv_cache = fixed_data_cache[
            fixed_stops[2] : fixed_stops[3]
        ].reshape(packed_shape_vv)
        assembly_workspace = _create_sequential_assembly_workspace(
            normal_plan,
            cross_size=baseline.local_operator.cross_size,
            rank_u=r_u,
            rank_v=r_v,
            physical_adjoint_scratch_size=(
                physical_adjoint_plan.max_group_size
            ),
            u_nonlinear_hidden_size=(
                self.u_manifold.hidden_size
                if isinstance(self.u_manifold, NonlinearDecoderManifold)
                else None
            ),
            v_nonlinear_hidden_size=(
                self.v_manifold.hidden_size
                if isinstance(self.v_manifold, NonlinearDecoderManifold)
                else None
            ),
        )

        baseline_cross_hash = stable_json_hash(
            {
                "ordered_subdomain_cross_plan_sha256": [
                    plan.map_hash() for plan in baseline.cross_plans
                ]
            }
        )
        reduced_cross_hash = stable_json_hash(
            {
                "ordered_reduced_target_cross_plan_sha256": [
                    plan.map_hash() for plan in reduced_cross_plans
                ]
            }
        )
        local_operator_hash = baseline.local_operator.metadata_hash()
        normal_pattern_hash = normal_plan.pattern_hash()
        reduced_layout_hash = stable_json_hash(
            reduced_layout.to_canonical_dict()
        )

        object.__setattr__(self, "grid", baseline.grid)
        object.__setattr__(self, "decomposition", baseline.decomposition)
        object.__setattr__(self, "state_layout", baseline.state_layout)
        object.__setattr__(
            self,
            "canonical_state_layout",
            baseline.canonical_state_layout,
        )
        object.__setattr__(self, "cross_plans", baseline.cross_plans)
        object.__setattr__(self, "local_grid", baseline.local_grid)
        object.__setattr__(self, "local_operator", baseline.local_operator)
        object.__setattr__(self, "reduced_layout", reduced_layout)
        object.__setattr__(
            self,
            "reduced_cross_plans",
            reduced_cross_plans,
        )
        object.__setattr__(self, "normal_assembly_plan", normal_plan)
        object.__setattr__(
            self,
            "_physical_adjoint_plan",
            physical_adjoint_plan,
        )
        object.__setattr__(self, "_fixed_data_cache", fixed_data_cache)
        object.__setattr__(self, "_fixed_uu_cache", fixed_uu_cache)
        object.__setattr__(self, "_fixed_uv_cache", fixed_uv_cache)
        object.__setattr__(self, "_fixed_vu_cache", fixed_vu_cache)
        object.__setattr__(self, "_fixed_vv_cache", fixed_vv_cache)
        object.__setattr__(
            self,
            "_assembly_workspace",
            assembly_workspace,
        )
        object.__setattr__(
            self,
            "_a_st_assembly_backend",
            a_st_assembly_backend,
        )
        object.__setattr__(self, "_model_token", object())
        object.__setattr__(self, "_cache_generation", 0)
        object.__setattr__(
            self,
            "_baseline_cross_plans_sha256",
            baseline_cross_hash,
        )
        object.__setattr__(
            self,
            "_reduced_cross_plans_sha256",
            reduced_cross_hash,
        )
        object.__setattr__(
            self,
            "_local_operator_sha256",
            local_operator_hash,
        )
        object.__setattr__(
            self,
            "_normal_equation_pattern_sha256",
            normal_pattern_hash,
        )
        object.__setattr__(
            self,
            "_reduced_layout_sha256",
            reduced_layout_hash,
        )

    def encode_global(self, x: Float64Vector) -> Float64Vector:
        """Encode one DD-ordered full state into reduced subdomain ordering."""

        encoded = np.empty(self.reduced_layout.size, dtype=np.float64)
        for sid in range(self.reduced_layout.nsub):
            encoded[self.reduced_layout.u_slice(sid)] = self.u_manifold.encode(
                x[self.state_layout.u_slice(sid)]
            )
            encoded[self.reduced_layout.v_slice(sid)] = self.v_manifold.encode(
                x[self.state_layout.v_slice(sid)]
            )
        return encoded

    def decode_global(self, z: Float64Vector) -> Float64Vector:
        """Decode a reduced state into the baseline DD full-state ordering."""

        decoded = np.empty(self.state_layout.state_size, dtype=np.float64)
        for sid in range(self.reduced_layout.nsub):
            decoded[self.state_layout.u_slice(sid)] = self.u_manifold.decode(
                z[self.reduced_layout.u_slice(sid)]
            )
            decoded[self.state_layout.v_slice(sid)] = self.v_manifold.decode(
                z[self.reduced_layout.v_slice(sid)]
            )
        return decoded

    def from_fom_state(self, state_canonical: npt.ArrayLike) -> Float64Vector:
        """Delegate canonical-to-DD conversion to the approved baseline."""

        return self.baseline_model.from_fom_state(state_canonical)

    def to_fom_state(self, state_dd: npt.ArrayLike) -> Float64Vector:
        """Delegate DD-to-canonical conversion to the approved baseline."""

        return self.baseline_model.to_fom_state(state_dd)

    def _validate_and_consume_linearization_cache(
        self,
        cache: object,
    ) -> DDROMLinearizationCache:
        if not isinstance(cache, DDROMLinearizationCache):
            raise TypeError(
                "cache must be DDROMLinearizationCache produced by "
                "assemble_residual_gradient_phase"
            )
        if cache.model_token is not self._model_token:
            raise ValueError("linearization cache belongs to another model")
        if cache.generation != self._cache_generation:
            raise RuntimeError("linearization cache is stale")
        if cache.consumed:
            raise RuntimeError("linearization cache has already been consumed")
        if cache.normal_plan is not self.normal_assembly_plan:
            raise ValueError("linearization cache normal plan does not match")
        if cache.normal_plan_hash != self._normal_equation_pattern_sha256:
            raise ValueError("linearization cache normal-plan hash does not match")

        structure = self.local_operator.jacobian_structure
        fixed_arrays = (
            (
                "fixed_uu",
                cache.fixed_uu,
                self._fixed_uu_cache,
                structure.uu.nnz,
            ),
            (
                "fixed_uv",
                cache.fixed_uv,
                self._fixed_uv_cache,
                structure.uv.nnz,
            ),
            (
                "fixed_vu",
                cache.fixed_vu,
                self._fixed_vu_cache,
                structure.vu.nnz,
            ),
            (
                "fixed_vv",
                cache.fixed_vv,
                self._fixed_vv_cache,
                structure.vv.nnz,
            ),
        )
        for name, cached, expected, fixed_size in fixed_arrays:
            if (
                not isinstance(cached, np.ndarray)
                or cached.dtype != np.dtype(np.float64)
                or cached.shape != (self.reduced_layout.nsub, fixed_size)
                or not cached.flags.c_contiguous
            ):
                raise ValueError(
                    f"linearization cache {name} has an invalid shape or dtype"
                )
            if cached is not expected:
                raise ValueError(f"linearization cache {name} storage changed")

        workspace = self._assembly_workspace
        expected_jacobian_counts = self.reduced_layout.nsub
        u_owned_jacobians = (
            ()
            if workspace.u_decoder_batch is None
            else workspace.u_decoder_batch.jacobians
        )
        v_owned_jacobians = (
            ()
            if workspace.v_decoder_batch is None
            else workspace.v_decoder_batch.jacobians
        )
        expected_shapes = (
            (
                cache.u_full_jacobians,
                u_owned_jacobians,
                self.u_manifold,
                self.reduced_layout.r_u,
                "u",
            ),
            (
                cache.v_full_jacobians,
                v_owned_jacobians,
                self.v_manifold,
                self.reduced_layout.r_v,
                "v",
            ),
        )
        N_local = self.decomposition.N_local
        for (
            jacobians,
            owned_jacobians,
            manifold,
            rank,
            field_name,
        ) in expected_shapes:
            if isinstance(manifold, NonlinearDecoderManifold):
                if jacobians is not owned_jacobians:
                    raise ValueError(
                        f"linearization cache {field_name} nonlinear decoder "
                        "Jacobian storage changed"
                    )
                continue
            if len(jacobians) != expected_jacobian_counts:
                raise ValueError(
                    "linearization cache must contain one decoder Jacobian per "
                    "subdomain and field"
                )
            for source_sid, jacobian in enumerate(jacobians):
                _validate_full_decoder_jacobian(
                    jacobian,
                    expected_shape=(N_local, rank),
                    field=cast(FieldName, field_name),
                    source_sid=source_sid,
                )

        _finite_time_arguments(t_new=cache.t_new, dt=cache.dt)
        cache.consumed = True
        return cache

    def assemble_residual_gradient_phase(
        self,
        z_new: Float64Vector,
        x_old: Float64Vector,
        *,
        t_new: float,
        dt: float,
        reused_decoded_state: Float64Vector | None = None,
        reused_u_full_jacobians: tuple[FullDecoderJacobian, ...] | None = None,
        reused_v_full_jacobians: tuple[FullDecoderJacobian, ...] | None = None,
    ) -> tuple[ReducedResidualGradientEvaluation, DDROMLinearizationCache]:
        """Evaluate the residual and gradient and retain exact Phase-B data.

        A time-step caller may pass the decoded state and exact decoder
        Jacobian tuples produced by this model's immediately preceding
        terminal Phase A.  Those objects are trusted read-only aliases for the
        same ``z_new``: no copying or repeated decoder work is performed.  The
        handoff is valid only for sequential execution on this model, with no
        intervening Phase-A call.  Residuals, fixed physical Jacobian data,
        physical adjoints, and the reduced gradient are always recomputed for
        the current ``x_old`` and ``dt``.
        """

        start = time.perf_counter()
        generation = self._cache_generation + 1
        object.__setattr__(self, "_cache_generation", generation)
        resolved_time, resolved_dt = _finite_time_arguments(
            t_new=t_new,
            dt=dt,
        )

        workspace = self._assembly_workspace
        if reused_decoded_state is None:
            decoded_state = np.empty(
                self.state_layout.state_size,
                dtype=np.float64,
            )
            u_full_jacobians = _decode_full_sources(
                z_new,
                decoded_state,
                reduced_layout=self.reduced_layout,
                state_layout=self.state_layout,
                manifold=self.u_manifold,
                field="u",
                nonlinear_batch_workspace=workspace.u_decoder_batch,
            )
            v_full_jacobians = _decode_full_sources(
                z_new,
                decoded_state,
                reduced_layout=self.reduced_layout,
                state_layout=self.state_layout,
                manifold=self.v_manifold,
                field="v",
                nonlinear_batch_workspace=workspace.v_decoder_batch,
            )
        else:
            decoded_state = reused_decoded_state
            u_full_jacobians = cast(
                tuple[FullDecoderJacobian, ...],
                reused_u_full_jacobians,
            )
            v_full_jacobians = cast(
                tuple[FullDecoderJacobian, ...],
                reused_v_full_jacobians,
            )

        residual = np.empty(self.state_layout.state_size, dtype=np.float64)
        gradient = np.empty(self.reduced_layout.size, dtype=np.float64)

        for target_sid, target_plan in enumerate(self.reduced_cross_plans):
            gather_reduced_subdomain_cross_uv_into(
                decoded_state,
                target_plan.source_u_state_indices,
                target_plan.flat_multipliers,
                target_plan.flat_offsets_u,
                target_plan.flat_offsets_v,
                target_plan.N_local,
                workspace.u_cross,
                workspace.v_cross,
            )
            u_residual_slice = self.state_layout.u_slice(target_sid)
            v_residual_slice = self.state_layout.v_slice(target_sid)
            fixed_uu = self._fixed_uu_cache[target_sid]
            fixed_uv = self._fixed_uv_cache[target_sid]
            fixed_vu = self._fixed_vu_cache[target_sid]
            fixed_vv = self._fixed_vv_cache[target_sid]
            self.local_operator.residual_and_fixed_jacobian_fused_into(
                workspace.u_cross,
                workspace.v_cross,
                x_old[u_residual_slice],
                x_old[v_residual_slice],
                dt=resolved_dt,
                residual_u_out=residual[u_residual_slice],
                residual_v_out=residual[v_residual_slice],
                fixed_uu_out=fixed_uu,
                fixed_uv_out=fixed_uv,
                fixed_vu_out=fixed_vu,
                fixed_vv_out=fixed_vv,
            )

        accumulate_packed_physical_adjoint(
            fixed_data=self._fixed_data_cache,
            plan=self._physical_adjoint_plan,
            residual=residual,
            scratch=workspace.physical_adjoint_scratch,
            physical_adjoint_out=workspace.physical_adjoints,
        )

        u_physical_adjoints = workspace.physical_adjoints[0]
        v_physical_adjoints = workspace.physical_adjoints[1]
        gradient_blocks = gradient.reshape(
            self.reduced_layout.nsub,
            self.reduced_layout.local_size,
        )
        rank_u = self.reduced_layout.r_u
        u_identity = isinstance(self.u_manifold, IdentityManifold)
        v_identity = isinstance(self.v_manifold, IdentityManifold)
        u_dense = not u_identity and all(
            isinstance(jacobian, np.ndarray)
            for jacobian in u_full_jacobians
        )
        v_dense = not v_identity and all(
            isinstance(jacobian, np.ndarray)
            for jacobian in v_full_jacobians
        )

        for source_sid in range(self.reduced_layout.nsub):
            u_gradient = gradient_blocks[source_sid, :rank_u]
            v_gradient = gradient_blocks[source_sid, rank_u:]
            if u_identity:
                u_gradient[:] = u_physical_adjoints[source_sid]
            elif u_dense:
                u_jacobian = u_full_jacobians[source_sid]
                assert isinstance(u_jacobian, np.ndarray)
                np.matmul(
                    u_jacobian.T,
                    u_physical_adjoints[source_sid],
                    out=u_gradient,
                )
            else:
                _apply_decoder_jacobian_transpose(
                    u_full_jacobians[source_sid],
                    u_physical_adjoints[source_sid],
                    out=u_gradient,
                )
            if v_identity:
                v_gradient[:] = v_physical_adjoints[source_sid]
            elif v_dense:
                v_jacobian = v_full_jacobians[source_sid]
                assert isinstance(v_jacobian, np.ndarray)
                np.matmul(
                    v_jacobian.T,
                    v_physical_adjoints[source_sid],
                    out=v_gradient,
                )
            else:
                _apply_decoder_jacobian_transpose(
                    v_full_jacobians[source_sid],
                    v_physical_adjoints[source_sid],
                    out=v_gradient,
                )

        elapsed = time.perf_counter() - start
        cache = DDROMLinearizationCache(
            model_token=self._model_token,
            generation=generation,
            consumed=False,
            t_new=resolved_time,
            dt=resolved_dt,
            u_full_jacobians=u_full_jacobians,
            v_full_jacobians=v_full_jacobians,
            fixed_uu=self._fixed_uu_cache,
            fixed_uv=self._fixed_uv_cache,
            fixed_vu=self._fixed_vu_cache,
            fixed_vv=self._fixed_vv_cache,
            normal_plan=self.normal_assembly_plan,
            normal_plan_hash=self._normal_equation_pattern_sha256,
        )
        evaluation = ReducedResidualGradientEvaluation(
            decoded_state=decoded_state,
            residual=residual,
            gradient=gradient,
            phase_seconds=elapsed,
            metadata={
                "model": "BurgersDDROMModel",
                "phase": "residual_gradient",
                "state_ordering": "subdomain-major_[u_s;v_s]",
                "reduced_ordering": "subdomain-major_[z_u_s;z_v_s]",
                "gradient_assembly": "physical_adjoint_then_decoder_transpose",
                "fixed_jacobian_cache": "packed_per_target",
                "decoder_jacobian_cache": (
                    "workspace_direct_write_nonlinear_or_exact_allocating"
                ),
                "decoder_batching": {
                    "rule": "round(sqrt(nsub))",
                    "size": workspace.decoder_chunk_size,
                    "mode": "single_thread_float64_batched_gemm_csr",
                    "u_enabled": workspace.u_decoder_batch is not None,
                    "v_enabled": workspace.v_decoder_batch is not None,
                },
                "residual_scaling": "(x_new-x_old)/dt+C-nu*L",
                "parallelism": "none",
                "t_new": resolved_time,
                "dt": resolved_dt,
                "cache_generation": generation,
                "baseline_cross_plans_sha256": (
                    self._baseline_cross_plans_sha256
                ),
                "reduced_cross_plans_sha256": (
                    self._reduced_cross_plans_sha256
                ),
                "local_operator_sha256": self._local_operator_sha256,
                "normal_equation_pattern_sha256": (
                    self._normal_equation_pattern_sha256
                ),
                "reduced_layout_sha256": self._reduced_layout_sha256,
            },
        )
        return evaluation, cache

    def assemble_normal_matrix_phase(
        self,
        cache: object,
        *,
        matrix_format: NormalMatrixFormat,
    ) -> NormalMatrixPhaseEvaluation:
        """Consume one Phase-A cache and assemble only the normal matrix."""

        start = time.perf_counter()
        resolved_format = _normal_matrix_format(matrix_format)
        resolved_cache = self._validate_and_consume_linearization_cache(cache)
        u_full_jacobians = resolved_cache.u_full_jacobians
        v_full_jacobians = resolved_cache.v_full_jacobians
        dense_matrix: npt.NDArray[np.float64] | None
        sparse_block_values: npt.NDArray[np.float64] | None
        if resolved_format == "dense":
            dense_matrix = np.zeros(
                (self.reduced_layout.size, self.reduced_layout.size),
                dtype=np.float64,
            )
            sparse_block_values = None
        else:
            dense_matrix = None
            sparse_block_values = np.zeros(
                (
                    len(self.normal_assembly_plan.upper_block_pairs),
                    self.normal_assembly_plan.block_size,
                    self.normal_assembly_plan.block_size,
                ),
                dtype=np.float64,
            )

        assembly_workspace = self._assembly_workspace
        a_st_assembly_backend = self._a_st_assembly_backend
        structure = self.local_operator.jacobian_structure

        for target_sid, target_plan in enumerate(self.reduced_cross_plans):
            fixed_uu = resolved_cache.fixed_uu[target_sid]
            fixed_uv = resolved_cache.fixed_uv[target_sid]
            fixed_vu = resolved_cache.fixed_vu[target_sid]
            fixed_vv = resolved_cache.fixed_vv[target_sid]
            if a_st_assembly_backend == "compact_csr":
                u_tangents = (
                    materialize_reduced_cross_tangents_from_cached_jacobians(
                        target_plan,
                        u_full_jacobians,
                        field="u",
                    )
                )
                v_tangents = (
                    materialize_reduced_cross_tangents_from_cached_jacobians(
                        target_plan,
                        v_full_jacobians,
                        field="v",
                    )
                )
                jacobian_uu = structure.uu.csr_from_data(fixed_uu)
                jacobian_uv = structure.uv.csr_from_data(fixed_uv)
                jacobian_vu = structure.vu.csr_from_data(fixed_vu)
                jacobian_vv = structure.vv.csr_from_data(fixed_vv)
            elif a_st_assembly_backend == "numba":
                u_tangents = ()
                v_tangents = ()
            else:
                raise RuntimeError(
                    "unrecognized captured A_st assembly backend "
                    f"{a_st_assembly_backend!r}"
                )

            target_source_rows = (
                self.normal_assembly_plan.target_source_residual_rows[target_sid]
            )
            target_projection_plans = (
                self.normal_assembly_plan.target_source_projection_plans[
                    target_sid
                ]
            )
            local_blocks: list[LocalReducedBlock] = []
            full_buffer_index = 0
            compact_buffer_index = 0
            for source_index, (
                source_plan,
                projection_plan,
                source_residual_rows,
            ) in enumerate(
                zip(
                    target_plan.sources,
                    target_projection_plans,
                    target_source_rows,
                    strict=True,
                )
            ):
                if a_st_assembly_backend == "numba":
                    full_jacobian_u = u_full_jacobians[
                        source_plan.source_sid
                    ]
                    full_jacobian_v = v_full_jacobians[
                        source_plan.source_sid
                    ]
                    dense_projection = not (
                        isinstance(full_jacobian_u, sp.csr_matrix)
                        and isinstance(full_jacobian_v, sp.csr_matrix)
                    )
                    dense_output: Float64Matrix | None = None
                    if dense_projection:
                        if source_residual_rows is None:
                            dense_output = (
                                assembly_workspace.full_local_blocks[
                                    full_buffer_index
                                ]
                            )
                            full_buffer_index += 1
                        else:
                            row_count = int(source_residual_rows.size)
                            dense_output = (
                                assembly_workspace.compact_local_blocks[
                                    compact_buffer_index
                                ][:row_count, :]
                            )
                            compact_buffer_index += 1
                    local_block = assemble_direct_reduced_jacobian_block(
                        fixed_uu=fixed_uu,
                        fixed_uv=fixed_uv,
                        fixed_vu=fixed_vu,
                        fixed_vv=fixed_vv,
                        projection_plan=projection_plan,
                        full_jacobian_u=full_jacobian_u,
                        full_jacobian_v=full_jacobian_v,
                        out=dense_output,
                    )
                elif a_st_assembly_backend == "compact_csr":
                    local_block = build_local_reduced_jacobian_block(
                        jacobian_uu=jacobian_uu,
                        jacobian_uv=jacobian_uv,
                        jacobian_vu=jacobian_vu,
                        jacobian_vv=jacobian_vv,
                        source_plan=source_plan,
                        tangent_u=u_tangents[source_index],
                        tangent_v=v_tangents[source_index],
                        residual_rows=source_residual_rows,
                    )
                else:
                    raise RuntimeError(
                        "unrecognized captured A_st assembly backend "
                        f"{a_st_assembly_backend!r}"
                    )
                local_blocks.append(local_block)

            contributions = (
                self.normal_assembly_plan.target_normal_contributions[target_sid]
            )
            target_batched_block_slots = (
                assembly_workspace.target_sparse_normal_block_slots[target_sid]
            )
            batched_normal_block_count = 0
            for contribution in contributions:
                source_t = target_plan.sources[contribution.source_t_index]
                source_q = target_plan.sources[contribution.source_q_index]
                sid_t = source_t.source_sid
                sid_q = source_q.source_sid
                left = local_blocks[contribution.source_t_index]
                right = local_blocks[contribution.source_q_index]
                full_self_product = (
                    contribution.source_t_index
                    == contribution.source_q_index
                    and target_source_rows[
                        contribution.source_t_index
                    ]
                    is None
                )
                if resolved_format != "dense" and not full_self_product:
                    normal_out = assembly_workspace.sparse_normal_blocks[
                        batched_normal_block_count
                    ]
                else:
                    normal_out = assembly_workspace.normal_block
                normal_block = _dense_normal_block(
                    left,
                    right,
                    full_self_product=full_self_product,
                    t_row_positions=contribution.t_row_positions,
                    q_row_positions=contribution.q_row_positions,
                    selected_left_out=assembly_workspace.selected_left,
                    selected_right_out=assembly_workspace.selected_right,
                    symmetric_out=(
                        assembly_workspace.symmetric_normal_block
                    ),
                    out=normal_out,
                )
                if resolved_format == "dense":
                    assert dense_matrix is not None
                    accumulate_dense_normal_block(
                        dense_matrix,
                        normal_block,
                        sid_a=sid_t,
                        sid_b=sid_q,
                        reduced_layout=self.reduced_layout,
                    )
                else:
                    assert sparse_block_values is not None
                    if full_self_product:
                        sparse_block_values[
                            contribution.block_slot
                        ] += normal_block
                    else:
                        if normal_block is not normal_out:
                            raise RuntimeError(
                                "batched normal product did not reuse its output"
                            )
                        batched_normal_block_count += 1

            if resolved_format != "dense":
                assert sparse_block_values is not None
                if (
                    batched_normal_block_count
                    != target_batched_block_slots.size
                ):
                    raise RuntimeError(
                        "target normal batch count does not match its plan"
                    )
                _accumulate_sparse_normal_block_batch(
                    sparse_block_values,
                    assembly_workspace.sparse_normal_blocks,
                    target_batched_block_slots,
                )

            # All reduced Jacobian blocks are target-local and transient.
            local_blocks.clear()

        if resolved_format == "dense":
            assert dense_matrix is not None
            normal_matrix: (
                npt.NDArray[np.float64]
                | sp.spmatrix
                | SymmetricBlockMatrix
            ) = dense_matrix
        elif resolved_format == "symmetric_blocks":
            assert sparse_block_values is not None
            normal_matrix = SymmetricBlockMatrix(
                values=sparse_block_values,
                block_pairs=(
                    self.normal_assembly_plan.upper_block_pair_array
                ),
                diagonal_slots=(
                    self.normal_assembly_plan.diagonal_block_slots
                ),
                block_size=self.normal_assembly_plan.block_size,
                block_count=self.normal_assembly_plan.nsub,
                total_size=self.normal_assembly_plan.total_size,
            )
        else:
            assert sparse_block_values is not None
            normal_matrix = finalize_sparse_normal_matrix(
                sparse_block_values,
                plan=self.normal_assembly_plan,
                matrix_format=resolved_format,
            )

        return NormalMatrixPhaseEvaluation(
            normal_matrix=normal_matrix,
            matrix_format=resolved_format,
            phase_seconds=time.perf_counter() - start,
            metadata={
                "model": "BurgersDDROMModel",
                "phase": "normal_matrix",
                "state_ordering": "subdomain-major_[u_s;v_s]",
                "reduced_ordering": "subdomain-major_[z_u_s;z_v_s]",
                "matrix_format": resolved_format,
                "normal_matrix_triangle": (
                    "lower" if resolved_format == "csc_lower" else "full"
                ),
                "local_reduced_jacobian": "transient_A_st",
                "a_st_assembly_backend": a_st_assembly_backend,
                "global_reduced_jacobian": "not_materialized",
                "normal_equation_assembly": "cached_J_direct_local_H_scatter",
                "cache_generation": resolved_cache.generation,
                "parallelism": "none",
                "t_new": resolved_cache.t_new,
                "dt": resolved_cache.dt,
                "baseline_cross_plans_sha256": (
                    self._baseline_cross_plans_sha256
                ),
                "reduced_cross_plans_sha256": (
                    self._reduced_cross_plans_sha256
                ),
                "local_operator_sha256": self._local_operator_sha256,
                "normal_equation_pattern_sha256": (
                    self._normal_equation_pattern_sha256
                ),
                "reduced_layout_sha256": self._reduced_layout_sha256,
            },
        )

    def to_canonical_dict(self) -> dict[str, Any]:
        """Return deterministic setup metadata without runtime numerical data."""

        return {
            "model": "BurgersDDROMModel",
            "composition": "approved_BurgersDDFOMModel_local_objects",
            "grid": self.grid.to_canonical_dict(),
            "canonical_state_layout": (
                self.canonical_state_layout.to_canonical_dict()
            ),
            "dd_state_layout": self.state_layout.to_canonical_dict(),
            "decomposition": self.decomposition.to_canonical_dict(),
            "reduced_layout": self.reduced_layout.to_canonical_dict(),
            "reduced_layout_sha256": self._reduced_layout_sha256,
            "a_st_assembly_backend": self._a_st_assembly_backend,
            "u_manifold": _manifold_metadata(self.u_manifold),
            "v_manifold": _manifold_metadata(self.v_manifold),
            "baseline_cross_plan_hashes": [
                plan.map_hash() for plan in self.cross_plans
            ],
            "baseline_cross_plans_sha256": (
                self._baseline_cross_plans_sha256
            ),
            "reduced_cross_plan_hashes": [
                plan.map_hash() for plan in self.reduced_cross_plans
            ],
            "reduced_cross_plans_sha256": self._reduced_cross_plans_sha256,
            "local_grid": self.local_grid.to_canonical_dict(),
            "local_shared_operator": self.local_operator.to_canonical_dict(),
            "local_operator_sha256": self._local_operator_sha256,
            "normal_equation_block_plan": (
                self.normal_assembly_plan.to_canonical_dict()
            ),
            "normal_equation_pattern_sha256": (
                self._normal_equation_pattern_sha256
            ),
            "state_ordering": "subdomain-major_[u_s;v_s]",
            "reduced_ordering": "subdomain-major_[z_u_s;z_v_s]",
            "local_reduced_jacobian": "transient_A_st",
            "global_reduced_jacobian": "not_materialized",
            "gradient_assembly": "physical_adjoint_then_decoder_transpose",
            "fixed_jacobian_cache": "packed_per_target",
            "decoder_batching": {
                "rule": "round(sqrt(nsub))",
                "size": self._assembly_workspace.decoder_chunk_size,
                "mode": "single_thread_float64_batched_gemm_csr",
                "u_enabled": (
                    self._assembly_workspace.u_decoder_batch is not None
                ),
                "v_enabled": (
                    self._assembly_workspace.v_decoder_batch is not None
                ),
            },
            "normal_equation_assembly": "cached_J_direct_local_H_scatter",
            "residual_scaling": "(x_new-x_old)/dt+C-nu*L",
            "parallelism": "none",
        }

    def metadata_hash(self) -> str:
        """Hash the immutable DD-ROM setup description."""

        return stable_json_hash(self.to_canonical_dict())


__all__ = ["BurgersDDROMModel", "DDROMLinearizationCache"]
