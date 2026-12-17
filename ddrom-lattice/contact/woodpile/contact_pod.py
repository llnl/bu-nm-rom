"""Enrich local POD blocks using the current reduced iterate and contact forces."""

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter
import shutil
import gc
import numpy as np

from finite import GRID, advance
from corner_guard import START, evaluate
from parallel_woodpile import workers
from simulate import ipc
from volume_pod import ROOT, assemble_blocks, build
from volume_rule import apply
from volume_solve import sha
from volume_block import DirectModel
from woodpile_fast import FastSpecimen

# Keep the original eight-pitch enrichment budget for reproducibility.
# The packed solver checks its actual native offsets independently.
MAX_COORDINATES = int(np.sqrt(np.iinfo(np.int32).max))


def read(path):
    return json.loads(path.read_text())


def operators(m, u, depth, col):
    """Use the same sampled material rule, unilateral tractions and corner forces."""
    _, f, K, _ = FastSpecimen.material(m, u, True)
    y = (m.x + u.reshape(-1, 3))[m.nodes]
    H = m.wall(y, depth, True)[2]
    c = np.zeros_like(f)
    if len(col):
        c[m.dofs] = m.B.gradient(col, m.cm, y)
        H = H + m.B.hessian(col, m.cm, y, ipc.PSDProjectionMethod.CLAMP)
    f += c
    f[3 * m.nodes + 2] += m.dual[0] - m.dual[1]
    _, g, G = evaluate(m, u, depth)
    if g is not None:
        f += g
        c += g
        K = K + G
    return f, c, K, H.tocsr()


def snapshots(m, u, depth, col, sweeps):
    f, c, K, H = operators(m, u, depth, col)
    # No converged full-coordinate solve. Keep the intermediate responses
    # of a short diagonally preconditioned iteration on a frozen tangent.
    r = np.zeros_like(f)
    r[m.free] = -f[m.free]
    norm = float(np.linalg.norm(r))
    reduced = float(np.linalg.norm(m.T.T @ r))
    scale = K.diagonal().copy()
    scale[m.dofs] += H.diagonal()
    shift = 0.25
    inv = np.zeros_like(r)
    inv[m.free] = 1 / (np.maximum(1.0e-6, abs(scale[m.free])) + shift)
    x = np.zeros_like(r)
    p = inv * r
    rz = r @ p
    responses = []
    for j in range(1, sweeps + 1):
        y = K @ p + shift * p
        y[m.dofs] += H @ p[m.dofs]
        curvature = p @ y
        if curvature <= 0 or rz < 1.0e-22:
            break
        alpha = rz / curvature
        x += alpha * p
        r -= alpha * y
        if j in (1, 3, 6, 12, 20, 32, 48, 64, sweeps):
            responses.append(x.copy())
        z = inv * r
        new = r @ z
        p = z + (new / rz) * p
        rz = new
    if not responses:
        raise ArithmeticError("No positive response direction")
    return (
        np.stack(responses, axis=1),
        f,
        c,
        dict(
            residual_N=norm,
            reduced_N=reduced,
            contact_N=float(np.linalg.norm(c)),
            response_steps=j,
            snapshots=len(responses),
        ),
    )


def choose(blocks, X, f, c, limit, rank):
    # Rank by unbalanced force, giving extra weight to directly loaded
    # blocks. A shared trace is its own block, so there are no duplicate DOFs.
    items = []
    for i, b in enumerate(blocks):
        v = b.vectors
        r = f[b.dofs]
        r = r - v @ (v.T @ r)
        load = np.linalg.norm(c[b.dofs])
        err = np.linalg.norm(r)
        score = err**2 * (1 + load / (err + load + 1.0e-15))
        items.append((score, i))
    total = sum(t for t, _ in items)
    captured = 0.0
    choices = []
    for score, i in sorted(items, reverse=True):
        if captured >= 0.995 * total:
            break
        b = blocks[i]
        A = X[b.dofs]
        V = b.vectors
        for _ in range(2):
            A -= V @ (V.T @ A)
        U, s, _ = np.linalg.svd(A, full_matrices=False)
        k = min(rank, int(np.sum(s > 1.0e-9)))
        if k:
            captured += score
            for t in range(k):
                choices.append((score * (s[t] / s[0]) ** 1.3, i, t, U[:, t]))
    result = {}
    for _, i, t, v in sorted(choices, key=lambda x: -x[0])[:limit]:
        result.setdefault(str(i), []).append(v)
    return {k: np.column_stack(v) for k, v in result.items()}


def extend(blocks, additions, x):
    fixed = np.zeros_like(x, dtype=bool)
    fixed[:, :2] = abs(x[:, :2]) < 1.0e-10
    new = []
    offset = 0
    for i, b in enumerate(blocks):
        B = b.vectors
        if str(i) in additions:
            w = additions[str(i)]
            if np.max(abs(B.T @ w)) > 1.0e-8:
                raise ArithmeticError("Nonorthogonal addition")
            B = np.column_stack((B, w))
        new.append(replace(b, offset=offset, vectors=B))
        offset += B.shape[1]
    return assemble_blocks(new, fixed)


class Enrichment:
    coordinate_limit = MAX_COORDINATES

    def __init__(self, root, mask, cfg):
        self.root = root
        self.mask = mask
        self.cfg = cfg

    def model(self, T, B):
        m = DirectModel(8, T, B, self.mask, self.cfg["strict"], self.cfg["condense"])
        m.padding = self.cfg["late_padding"]
        m.guard_enabled = True
        m.trial = T
        return m

    def probe(self, m, start, d):
        return m.solve(start, d, m.T, tolerance=self.cfg["probe_tol"])[:2]

    def __call__(self, m, start, s, d):
        budget = min(self.cfg["mode_budget"], self.coordinate_limit - m.T.shape[1])
        if budget <= 0:
            return None, start
        if self.cfg.get("probe_tol"):
            # Stop the inexpensive guess once the contacts have settled.
            # Pass current tractions to the expansion. The final equilibrium
            # still has the original 2e-7 residual and 2e-8 platen tolerances.
            u, info = self.probe(m, start, d)
            z = (m.x + u.reshape(-1, 3))[m.nodes, 2]
            m.dual = np.maximum(
                0.0, m.dual + m.ktool * np.stack((z - (m.height - d), -z))
            )
        else:
            u, info, *_ = m.equilibrium(start, d, m.T)
        t = perf_counter()
        gc.collect()
        X, f, c, entry = snapshots(m, u, d, info[-1], self.cfg["sweeps"])
        added = choose(m.blocks, X, f, c, budget, self.cfg["per_block"])
        if not added:
            return None, u
        T, B = extend(m.blocks, added, m.x)
        np.testing.assert_allclose(T @ (T.T @ u), u, atol=1.0e-10, rtol=0)
        fresh = self.model(T, B)
        fresh.profile = deepcopy(m.profile)
        fresh.dual = m.dual.copy()
        fresh.steps = m.steps
        if self.cfg.get("probe_tol"):
            fresh.inexact = m.inexact
        counts = Counter()
        for k, w in added.items():
            counts[B[int(k)].piece.key.split("_")[0]] += w.shape[1]
        entry.update(
            strain=s,
            provisional_load_N=float(4 * info[1].sum()),
            modes=T.shape[1] - m.T.shape[1],
            blocks=len(added),
            families=dict(counts),
            coordinates=T.shape[1],
            build_s=perf_counter() - t,
        )
        fresh.profile.setdefault("corrections", []).append(entry)
        self.provisional = (u, m.dual, added)
        print("contact POD", s, entry, flush=True)
        return fresh, u

    def accept(self, m, i):
        u, dual, extra = self.provisional
        np.savez(self.root / f"update{i:03d}.npz", u=u, dual=dual, **extra)
        m.profile["corrections"][-1]["index"] = i
        self.provisional = None


def copy_path(source, root, cfg, stop):
    h = read(source / "ddfem8/history.json")
    phase = h["phase_totals_s"]
    assert phase["enriched_after"] <= stop
    if phase["enriched_after"] == stop:
        h["coordinates"] = phase["initial_coordinates"]
    rows = [r for r in h["states"] if r["strain"] <= stop]
    assert rows[-1]["strain"] == stop
    prefix = rows[-1]["online_s"]
    folder = root / "ddfem8"
    folder.mkdir()
    for j in range(len(rows)):
        for key in ("u", "dual"):
            name = f"{key}{j:03d}.npy"
            shutil.copyfile(source / "ddfem8" / name, folder / name)
    for name in ("onset.json",):
        shutil.copyfile(source / "ddfem8" / name, folder / name)
    h["states"] = rows
    h["phase_totals_s"] = {
        k: phase.get(k)
        for k in (
            "initial_coordinates",
            "enriched_after",
            "coupon_predictor_fraction",
            "row_predictions",
        )
    }
    h["phase_totals_s"]["prefix_online_s"] = prefix
    cfg["shared_prefix"] = dict(source=source.name, through=stop, online_s=prefix)
    (folder / "history.json").write_text(json.dumps(h, indent=2) + "\n")
    (root / "protocol.json").write_text(json.dumps(cfg, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "adaptive")
    p.add_argument("--sweeps", type=int, default=48)
    p.add_argument("--budget", type=int, default=600)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--probe-tol", type=float, default=0.0)
    p.add_argument("--late-coupon", action="store_true")
    args = p.parse_args()
    if (
        GRID != "uniform2"
        or min(args.rank, args.sweeps, args.budget) < 1
        or not 0 <= args.probe_tol <= 0.01
    ):
        p.error("Use the uniform2 case and positive enrichment settings")
    source = ROOT / "matched"
    cfg = read(source / "protocol.json")
    assert cfg["direct"] and cfg["grid"] == GRID and cfg["guard_after"] == START
    assert cfg["basis_sha256"] == sha(ROOT / "all.npz")
    assert cfg["rule_sha256"] == sha(ROOT / "eqp_all.npz")
    ipc.set_num_threads(workers(4))
    data = dict(np.load(ROOT / "all.npz"))
    stop = START
    if args.late_coupon:
        from contact_coupon import augment

        stop = read(source / "ddfem8/history.json")["phase_totals_s"]["enriched_after"]
        T, B = build(8, data, cfg["ranks"])
        bank = ROOT / "contact_modes.npz"
        data, cfg["augmented"] = augment(data, cfg["ranks"], dict(np.load(bank)))
        cfg["contact_basis_sha256"] = sha(bank)
    else:
        T, B = build(8, data, cfg["augmented"])
    mask = apply(8, dict(np.load(ROOT / "eqp_all.npz")))
    cfg.update(
        sweeps=args.sweeps,
        mode_budget=args.budget,
        per_block=args.rank,
        probe_tol=args.probe_tol,
        late_coupon=args.late_coupon,
    )
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    copy_path(source, root, cfg, stop)
    corr = Enrichment(root, mask, cfg)

    def factory(n):
        return corr.model(T, B)

    def expansion(n):
        R, blocks = build(n, data, cfg["augmented"])
        return corr.model(R, blocks), R

    for _ in advance(
        8,
        root / "ddfem8",
        T,
        cfg["requested_strains"],
        resume=True,
        model_factory=factory,
        enrichment=(lambda rows: rows[-1]["strain"] >= stop, expansion)
        if args.late_coupon
        else None,
        corrector=corr,
    ):
        pass


if __name__ == "__main__":
    main()
