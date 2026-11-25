"""Direct-coupling and static-assembly APIs for the DD full-order model."""

from ..indexing import DDStateLayout
from .assembly import (
    JacobianBlockKind,
    LocalBlockScatterPlan,
    StaticCSRAssemblyPlan,
    build_static_csr_assembly_plan,
)
from .coupling import (
    SideCouplingKind,
    SideCouplingPlan,
    SubdomainCrossPlan,
    build_subdomain_cross_plans,
    fill_subdomain_scalar_cross,
    fill_subdomain_scalar_cross_jacobian_action,
)
from .model import BurgersDDFOMModel, DDFOMLinearizationCache

__all__ = [
    "BurgersDDFOMModel",
    "DDFOMLinearizationCache",
    "DDStateLayout",
    "JacobianBlockKind",
    "LocalBlockScatterPlan",
    "SideCouplingKind",
    "SideCouplingPlan",
    "StaticCSRAssemblyPlan",
    "SubdomainCrossPlan",
    "build_static_csr_assembly_plan",
    "build_subdomain_cross_plans",
    "fill_subdomain_scalar_cross",
    "fill_subdomain_scalar_cross_jacobian_action",
]
