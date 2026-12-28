"""Check persistent tracer overturning before discarding compact-run states."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


AUDIT = Path(__file__).resolve().parent.parent / "rmi_dg_fine_20261225" / "audit"
sys.path.insert(0, str(AUDIT))
import persistent_folds as audit


def source_digest():
    return hashlib.sha256(Path(audit.__file__).read_bytes()).hexdigest()


def branch_cells(branches, dx):
    cells = []
    for row in branches:
        for branch in row["branches"]:
            left, right = branch["x_bounds"]
            turn = branch["turn_x"]
            cells.append([row["row_index"], round(left / dx), round(turn / dx), round(right / dx)])
    return sorted(cells)


def reference_masks(reference, summary, times):
    """Reuse the archived reference audit when its trajectory and source agree."""
    archive = AUDIT / "fold-persistence.json"
    if archive.is_file():
        evidence = json.loads(archive.read_text())
        archived = evidence["cases"][0]
        if (Path(evidence["reference"]).resolve() == reference.resolve()
                and archived["trajectory_sha256"] == summary["trajectory_sha256"]
                and evidence["source_sha256"] == source_digest()
                and np.array_equal(evidence["times"], times)):
            mask = np.zeros((len(times), summary["config"]["ny"]), dtype=bool)
            for frame, rows in enumerate(archived["persistent_row_indices_by_time"]):
                mask[frame, rows] = True
            return mask, archived["terminal_persistent_branches"]
    _, ref_times, fraction = audit.load_run(reference)
    if not np.array_equal(times, ref_times):
        raise ValueError("Persistent-fold comparison requires synchronized saved times")
    cfg = summary["config"]
    dx, dy = cfg["width"] / cfg["nx"], cfg["height"] / cfg["ny"]
    masks = audit.diagnose(fraction, dx, dy)
    report = audit.summarize(reference, summary, times, masks, dy, masks[3])
    return masks[3], report["terminal_persistent_branches"]


def persistent_report(q, cfg, times, reference):
    reference = Path(reference)
    summary = json.loads((reference / "summary.json").read_text())
    ref_cfg = summary["config"]
    varied = {"nx", "ny", "cfl"}
    if {key: v for key, v in asdict(cfg).items() if key not in varied} != {
            key: v for key, v in ref_cfg.items() if key not in varied}:
        raise ValueError("Persistent-fold comparison requires the same physical problem")
    if q.shape != (len(times), cfg.ny, cfg.nx, 5) or cfg.frames != len(times):
        raise ValueError("Unexpected dimensions in compact DG trajectory")
    reference_persistent, reference_branches = reference_masks(reference, summary, times)
    dx, dy = cfg.width / cfg.nx, cfg.height / cfg.ny
    masks = audit.diagnose(q[..., 4] / q[..., 0], dx, dy)
    persistent = masks[3]
    info = {"config": asdict(cfg), "family": "DD-FEM", "trajectory_sha256": None}
    result = audit.summarize("in-memory compact candidate", info, times, masks, dy, reference_persistent)
    candidate_cells = branch_cells(result["terminal_persistent_branches"], dx)
    ref_cells = branch_cells(reference_branches, ref_cfg["width"] / ref_cfg["nx"])
    same_mesh = (cfg.nx, cfg.ny) == (ref_cfg["nx"], ref_cfg["ny"])
    result.update({
        "reference": str(reference),
        "reference_trajectory_sha256": summary["trajectory_sha256"],
        "reference_persistent": audit.track(times, reference_persistent, ref_cfg["height"] / ref_cfg["ny"]),
        "persistent_masks_identical": bool(np.array_equal(persistent, reference_persistent)) if same_mesh else None,
        "terminal_branch_cell_columns": ["row", "left_edge", "turn_edge", "right_edge"],
        "terminal_branch_cells": candidate_cells,
        "reference_terminal_branch_cells": ref_cells,
        "terminal_branch_cells_identical": candidate_cells == ref_cells if same_mesh else None,
        "times": times.tolist(),
        "audit_source_sha256": source_digest(),
        "criteria": {
            "tracer_level": audit.LEVEL,
            "minimum_excursion_each_side": audit.EXCURSION,
            "minimum_axial_width_per_lobe": audit.MIN_BRANCH_WIDTH,
            "minimum_periodic_transverse_width": audit.MIN_TRANSVERSE_WIDTH,
            "minimum_consecutive_saved_frames": audit.MIN_CONSECUTIVE_FRAMES,
        },
    })
    return result
