"""Finite-volume spatial operators for the Burgers FOM."""

from .burgers_cross import (
    BurgersCrossOperator,
    BurgersCrossLinearizationCache,
    CrossJacobianStructure,
    CrossResidualEvaluation,
    FixedCrossJacobianWorkspace,
    FixedCSRPattern,
    SpatialEvaluation,
)
from .convection import (
    ConvectionEvaluation,
    ConvectionFixedJacobianPlan,
    ConvectionFixedJacobianWorkspace,
    ConvectionLinearizationCache,
    ConvectionOperator,
)
from .diffusion import DiffusionEvaluation, DiffusionOperator
from .face_maps import FaceConnectivity, build_face_connectivity
from .smooth_upwind import SmoothSplitEvaluation, smooth_split, smooth_upwind_flux

__all__ = [
    "BurgersCrossOperator",
    "BurgersCrossLinearizationCache",
    "ConvectionEvaluation",
    "ConvectionFixedJacobianPlan",
    "ConvectionFixedJacobianWorkspace",
    "ConvectionLinearizationCache",
    "ConvectionOperator",
    "CrossJacobianStructure",
    "CrossResidualEvaluation",
    "DiffusionEvaluation",
    "DiffusionOperator",
    "FaceConnectivity",
    "FixedCrossJacobianWorkspace",
    "FixedCSRPattern",
    "SmoothSplitEvaluation",
    "SpatialEvaluation",
    "build_face_connectivity",
    "smooth_split",
    "smooth_upwind_flux",
]
