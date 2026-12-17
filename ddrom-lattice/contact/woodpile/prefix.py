"""Solve independently until a post-contact load drop triggers enrichment."""

import json
from time import perf_counter
import numpy as np
from finite import GRID, GRIDS, HERE, advance
from finite_onset import refine
from corner_guard import START, LIMIT
from parallel_woodpile import workers
from simulate import ipc
from volume_pod import ROOT, build, describe
from volume_rule import apply
from volume_solve import buckle_steps, sha
from refined_predict import row_modes
from volume_block import DirectModel


def run():
    ipc.set_num_threads(workers(4))
    cfg = json.loads((HERE / "schedule.json").read_text())
    root = ROOT / "matched"
    folder = root / "ddfem8"
    start = perf_counter()
    basis = ROOT / "all.npz"
    rule = ROOT / "eqp_all.npz"
    data = dict(np.load(basis))
    assert data["sizes"].tolist() == [2, 4, 6] and GRID == "uniform2"
    T, blocks = build(8, data, cfg["ranks"])
    mask = apply(8, dict(np.load(rule)))
    cfg.update(
        grid=GRID,
        ipc_threads=workers(4),
        subdivisions=GRIDS[GRID],
        max_newton=1600,
        max_platen_iterations=160,
        direct=True,
        condense=True,
        guard=True,
        guard_after=START,
        guard_limit=LIMIT,
        strict=False,
        full_rule=False,
        roll_relax=True,
        row_predict=True,
        predict=True,
        counts=describe(blocks),
        training_sizes=data["sizes"].tolist(),
        six_stop=float(data["six_stop"]),
        retained=int(np.count_nonzero(mask)),
        total=mask.size,
        trial_nonzeros=T.nnz,
        basis_sha256=sha(basis),
        rule_sha256=sha(rule),
        setup_s=perf_counter() - start,
    )
    root.mkdir(exist_ok=False)
    (root / "protocol.json").write_text(json.dumps(cfg, indent=2) + "\n")

    def factory(n):
        m = DirectModel(n, T, blocks, mask, False, True)
        m.padding = cfg["padding"]
        m.guard_enabled = m.roll_relax = True
        m.row_modes = row_modes(m.x, T, cfg["six_stop"], coupon="coupon6")
        m.predictors = buckle_steps(m.x, T, cfg["six_stop"])
        return m

    # Use only the reduced reaction history. No 8 x 8 FEM data are read here.
    for s in advance(8, folder, T, cfg["requested_strains"], model_factory=factory):
        path = folder / "history.json"
        h = json.loads(path.read_text())
        rows = h["states"]
        if (
            len(rows) >= 2
            and all(a["parallel_stencils_in_quarter"] for a in rows[-2:])
            and rows[-1]["load_N"] < 0.97 * rows[-2]["load_N"]
        ):
            h["phase_totals_s"].update(enriched_after=s, initial_coordinates=T.shape[1])
            path.write_text(json.dumps(h, indent=2) + "\n")
            break
    else:
        raise RuntimeError("No post-contact load drop on this trajectory")
    onset = refine("ddfem8", T, source=folder, model_factory=factory)
    (folder / "onset.json").write_text(json.dumps(onset, indent=2) + "\n")
    print("First contact", onset["bracket"], flush=True)


if __name__ == "__main__":
    run()
