"""Local linear dictionaries and joint LSPG for passive tracer transport."""

from .assembly import assemble
from .problem import CASES, Fourier, Native
from .solver import Accelerated, Blocked, Fused
from .training import fit

__all__ = ["CASES", "Accelerated", "assemble", "build", "fit"]


def build(case, fit, row, *, cache=None):
    """Instantiate one recorded configuration, with no access to measured outputs.

    Pass a fresh cache per set of fitted dictionaries to reuse static operators.
    """
    variant = row["variant"]
    if variant == "native":
        return Native(case)
    if variant == "fourier":
        steps = int(row["steps"])
        if steps < 1 or case.steps % steps:
            raise ValueError("Incompatible time stride")
        return Fourier(
            case, int(row["n"]), case.steps // steps, int(row["interpolation"])
        )
    if variant not in ("batched", "layered") or row["method"] not in (
        "lspg-pod",
        "lspg-modal",
    ):
        raise ValueError(f"Unsupported solver {row['id']}")
    kind = row["method"].split("-")[1]
    impl = row["implementation"]
    top = (int(row["top_b"]), int(row["top_rank"])) if variant == "layered" else ()
    parent = assemble(
        case,
        fit,
        int(row["b"]),
        int(row["rank"]),
        *top,
        kind=kind,
        optimized=impl != "parent",
        cache=cache,
    )
    if impl == "parent":
        return parent
    if impl == "direct":
        return Accelerated(parent)
    budget = float(row["budget"])
    if impl in ("zero", "fused", "local"):
        return Fused(parent, budget)
    if impl == "blocks":
        return Blocked(parent, budget)
    raise ValueError(f"Unsupported implementation {impl}")
