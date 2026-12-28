"""Run frozen RMI EQP with optional exact transverse translation reuse."""
from argparse import ArgumentParser
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

import fom
import run_case as archived


def repeated_config(cfg, periods, tile):
    if periods == 1:
        return cfg
    if cfg.ny % periods or cfg.mode % periods or (cfg.ny//periods) % tile:
        raise ValueError("The initial mode, mesh and frozen tile rows must align with the period count")
    return replace(cfg, ny=cfg.ny//periods, height=cfg.height/periods, mode=cfg.mode//periods)


def period_data(q, rows, periods):
    sample = q[:rows]
    for block in range(1, periods):
        np.testing.assert_allclose(sample, q[block*rows:(block+1)*rows], atol=2e-12, rtol=0)
    return np.ascontiguousarray(sample)


def main():
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--periods", type=int, default=1)
    parser.add_argument("--flux-variant", choices=("archived-llf", "linear-acoustic", "inline-hllc",
                                                  "vector-hllc", "vector-llf"), default="archived-llf")
    parser.add_argument("--secondary-reference", type=Path)
    args, remaining = parser.parse_known_args()
    if args.periods < 1:
        parser.error("Use a positive period count")
    study = Path(__file__).resolve().parent
    old_solve, old_write = archived.solve, archived.write
    previous_source = archived.SOURCE
    # Candidate sources use the archived ABI. A flux mode above 2 selects
    # a different baseline while preserving the original argument contract.
    if args.flux_variant != "archived-llf":
        archived.SOURCE = study/"sweep_solver.c"
    if args.flux_variant.startswith("vector-"):
        archived.SOURCE = study/"vector_solver.c"
    latest = {}
    original_score = archived.assessment.score

    def wrapped_solve(cfg, q0, model, wx, wy, mode, tolerance):
        sub = repeated_config(cfg, args.periods, model.tile)
        if args.flux_variant == "linear-acoustic" and mode == 2:
            mode = 3
        elif args.flux_variant == "inline-hllc" and mode == 0:
            mode = 4
        elif args.flux_variant == "vector-hllc" and mode == 0:
            mode = 5
        elif args.flux_variant == "vector-llf" and mode == 2:
            if np.any(wx) or np.any(wy):
                raise ValueError("Vector LLF supports binary guarded faces only")
            mode = 6
        q, times, budgets, steps, stats, elapsed = old_solve(
            sub, period_data(q0, sub.ny, args.periods), model,
            period_data(wx, sub.ny, args.periods), period_data(wy, sub.ny, args.periods), mode, tolerance)
        started = perf_counter()
        if args.periods > 1:
            q = np.tile(q, (1,args.periods,1,1))
            budgets = budgets*args.periods
            stats.peak_conservation *= args.periods
        gathering = perf_counter()-started
        latest.update({"computed_ny": sub.ny, "online_period_expansion_seconds": gathering})
        return q, times, budgets, steps, stats, elapsed+gathering

    def wrapped_write(path, value):
        if path.name in ("protocol.json", "summary.json"):
            value.update({"translated_periods": args.periods, "flux_variant": args.flux_variant,
                          "translation_driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
            if args.flux_variant != "archived-llf":
                flux_source = "flux_vector.h" if args.flux_variant.startswith("vector-") else "flux_scalar.h"
                for source in (study/flux_source, previous_source):
                    if source.exists():
                        value["compiled_sources"][source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
            value.update(latest)
            if "quadrature_fraction" in value:
                value["full_domain_hllc_fraction"] = value["quadrature_fraction"]/args.periods
        old_write(path, value)

    def extra_score(candidate, reference):
        result = original_score(candidate, reference)
        if args.secondary_reference is not None:
            old_write(candidate/"same-cfl-score.json", original_score(candidate, args.secondary_reference))
        return result

    sys.argv = [sys.argv[0], *remaining]
    with (patch.object(archived, "solve", wrapped_solve),
          patch.object(archived, "write", wrapped_write),
          patch.object(archived.assessment, "score", extra_score)):
        archived.main()


if __name__ == "__main__":
    main()
