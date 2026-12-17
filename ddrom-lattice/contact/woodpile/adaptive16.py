"""Adaptive 16-pitch DD-FEM driven only by the reduced woodpile's contact history."""

import argparse
from time import perf_counter
from pathlib import Path
import shutil
import numpy as np
from contact_pod import Enrichment, extend
from simulate import PITCH
from transfer16 import (
    TARGET,
    save,
    read,
    N,
    ROOT,
    PackedModel,
    transfer,
    source,
    advance,
    ipc,
    sha,
)


def update_file(event):
    step = event.get("pass_index", 0)
    tail = f"_{step}" if step else ""
    return f"update{event['index']:03d}{tail}.npz"


class Adaptive16(Enrichment):
    # Packed arrays have their own bounds checks. Avoid the old dense 8-pitch ceiling.
    coordinate_limit = 200000

    def __call__(self, m, start, s, d):
        opts = self.cfg
        if s > opts.get("late_from", 0.5):
            self.cfg = dict(
                opts,
                mode_budget=opts["late_budget"],
                sweeps=opts["dense_sweeps"],
                per_block=opts["dense_rank"],
            )
        elif s > opts.get("dense_from", 0.5):
            self.cfg = dict(
                opts,
                mode_budget=opts["dense_budget"],
                sweeps=opts["dense_sweeps"],
                per_block=opts["dense_rank"],
            )
        try:
            passes = opts.get("passes", 1) if s >= opts.get("repeat_from", 0.5) else 1
            self.pending = []
            current = m
            for j in range(passes):
                newer, guess = super().__call__(current, start, s, d)
                if newer is None:
                    break
                newer.profile["corrections"][-1].update(pass_index=j)
                self.pending.append(self.provisional)
                current, start = newer, guess
            return (current if self.pending else None), start
        finally:
            self.cfg = opts

    def accept(self, m, i):
        for item, event in zip(
            self.pending, m.profile["corrections"][-len(self.pending) :], strict=True
        ):
            event["index"] = i
            u, dual, extra = item
            np.savez(self.root / update_file(event), u=u, dual=dual, **extra)
        self.pending = []
        self.provisional = None

    def probe(self, m, start, d):
        late = bool(
            self.cfg.get("late_roll")
            and d / m.height >= self.cfg["late_trigger"] - 1e-10
        )
        key = "late_trial" if late else "roll_trial"
        if (not late and not self.cfg.get("roll")) or m.profile.get(key):
            return super().probe(m, start, d)
        # Once the last increment starts, use the previous support load
        # and the secant prediction before a near-neutral row can flip.
        early = late and self.cfg.get("predict_first", False)
        if early:
            u, info = start, None
        else:
            u, info = super().probe(m, start, d)
        # Search the alternating rolling mode when a bottom interior row
        # drifts by 1/5 pitch. Exclude the outer pair near the free edge.
        watch = [
            np.flatnonzero((m.x[:, 2] < 1e-9) & np.isclose(m.x[:, 1], i * PITCH))
            for i in range(1, N // 2 if late else N // 2 - 1)
        ]
        dy = np.array([u[1::3][idx].mean() for idx in watch])
        if late:
            # Find a lagging bottom row between two co-rotating neighbours.
            sign = np.zeros_like(dy)
            for i in range(1, len(dy) - 1):
                if (
                    abs(dy[i]) < 0.2 * PITCH
                    and dy[i - 1] * dy[i + 1] > 0
                    and min(abs(dy[i - 1]), abs(dy[i + 1])) > 0.25 * PITCH
                ):
                    sign[i] = np.sign(dy[i - 1])
            n = int(np.count_nonzero(sign))
            if not n:
                return super().probe(m, start, d) if early else (u, info)
            force = self.cfg["late_roll"] * float(
                m.dual[0].sum() if early else info[1].sum()
            )
            distance = self.cfg["late_distance"]
        else:
            n = int(np.argmax(abs(dy))) + 1
            if abs(dy[n - 1]) < 0.2 * PITCH:
                return u, info
            sign = np.sign(dy[n - 1]) * (-1.0) ** np.arange(n - 1, -1, -1)
            force = self.cfg["roll"] * float(info[1].sum())
            distance = self.cfg.get("roll_distance", 0.12)
        # Temporary linear potential, removed for the unforced trial solve.
        # Only use the alternate probe if it lowers the original energy.
        weights = np.zeros_like(u)
        for direction, idx in zip(sign, watch):
            weights[1::3][idx] = -direction * force / len(idx)
        b = m.T.T @ weights
        target = weights @ u - distance * PITCH * force * n
        old = m.energy(u, d)
        event = dict(
            strain=d / m.height,
            original_energy=old,
            before_probe=early,
            drift=dy.tolist(),
            rows=n,
            directions=sign.tolist(),
            force=force,
        )
        start_steps = m.steps
        print("Rolling mode trial", event, flush=True)
        m.anchor = None
        try:
            trial = u
            for _ in range(4):
                trial = m.solve(trial, d, m.T, predictor=(b, target))
                if weights @ trial <= target:
                    break
            event["biased_steps"] = m.steps - start_steps
            event["predictor_drift"] = [float(trial[1::3][idx].mean()) for idx in watch]
            print("Releasing predictor", event, flush=True)
            m.anchor = None
            alt, altinfo = super().probe(m, trial, d)
            E = m.energy(alt, d)
            event.update(
                energy=E,
                accepted=bool(
                    E < old and m.bounds(m.x + alt.reshape(-1, 3))[0].min() > 0
                ),
            )
            if event["accepted"]:
                u, info = alt, altinfo
        except (RuntimeError, ValueError) as exc:
            event.update(accepted=False, reason=str(exc))
        m.anchor = None
        event["steps"] = m.steps - start_steps
        m.profile[key] = event
        print("Roll trial result", event, flush=True)
        if info is None:
            return super().probe(m, start, d)
        return u, info

    def model(self, T, B):
        m = PackedModel(N, T, B, self.mask, self.cfg["strict"], self.cfg["condense"])
        m.padding = self.cfg["late_padding"]
        m.guard_enabled = m.long_snap = True
        m.trial = T
        m.max_platen_iterations = self.cfg["max_platen_iterations"]
        return m


def prefix(src, folder, levels):
    h = read(src / "history.json")
    n = next(
        i + 1 for i, r in enumerate(h["states"]) if r["parallel_stencils_in_quarter"]
    )
    rows = h["states"][:n]
    if [r["strain"] for r in rows] != levels[:n]:
        raise ValueError("The saved DD-FEM prefix is not on the prescribed grid")
    for i in range(n):
        for key in ("u", "dual"):
            p = f"{key}{i:03d}.npy"
            shutil.copyfile(src / p, folder / p)
    h["states"] = rows
    h["phase_totals_s"] = {
        "prefix_online_s": rows[-1]["online_s"],
        "initial_coordinates": h["coordinates"],
        "enriched_after": rows[-1]["strain"],
    }
    return h


def rebuild(folder, history, T, blocks):
    events = history["phase_totals_s"].get("corrections", [])
    if events:
        from finite import mesh

        x = mesh(N)[0]
        for event in events:
            i = event["index"]
            assert history["states"][i]["strain"] == event["strain"]
            with np.load(folder / update_file(event)) as f:
                extra = {k: f[k] for k in f.files if k.isdigit()}
            T, blocks = extend(blocks, extra, x)
            assert T.shape[1] == event["coordinates"]
    return T, blocks


def refinement(args):
    return dict(
        dense_from=args.dense_from,
        dense_budget=args.dense_budget,
        dense_sweeps=args.dense_sweeps,
        dense_rank=args.dense_rank,
        substeps=args.substeps,
        late_from=args.late_from,
        late_budget=args.late_budget,
        late_roll=args.late_roll,
        late_trigger=args.late_trigger,
        late_distance=args.late_distance,
        passes=args.passes,
        repeat_from=args.repeat_from,
        predict_first=args.predict_first,
        extra_levels=args.extra_levels,
    )


def solve(args):
    root = args.output
    dest = root / "ddfem16"
    cfg = source()
    src = args.reference / "base"
    initial = read(src / "protocol.json")
    levels = cfg["requested_strains"]
    assert args.stop in levels
    if args.resume:
        opts = read(root / "protocol.json")
        hist = read(dest / "history.json")
        if opts["prefix_source"] != sha(src / "history.json"):
            raise ValueError("Base trajectory changed since launch")
        assert hist["states"][-1]["strain"] < args.stop
    else:
        root.mkdir(parents=True, exist_ok=False)
        dest.mkdir()
        hist = prefix(src, dest, levels)
        assert hist["states"][-1]["strain"] < args.stop
    tic = perf_counter()
    T, blocks, mask, info = transfer(cfg, "contact")
    for k in (
        "grid",
        "pitches",
        "training_sizes",
        "hashes",
        "free",
        "instances",
        "total",
        "retained",
        "requested_strains",
    ):
        assert initial[k] == info[k], k
    if args.resume:
        assert all(opts[k] == v for k, v in info.items() if k != "transfer_s")
        T, blocks = rebuild(root, hist, T, blocks)
        assert T.shape[1] == hist["coordinates"]
    else:
        opts = dict(
            info,
            ipc_threads=args.ipc_threads,
            strict=cfg["strict"],
            condense=cfg["condense"],
            late_padding=cfg["late_padding"],
            max_platen_iterations=cfg["max_platen_iterations"],
            probe_tol=args.probe_tol,
            mode_budget=args.budget,
            per_block=args.rank,
            sweeps=args.sweeps,
            roll=args.roll,
            roll_distance=args.roll_distance,
            **refinement(args),
            prefix_length=len(hist["states"]),
            prefix_source=sha(src / "history.json"),
        )
    ipc.set_num_threads(opts.get("ipc_threads", 4))
    corr = Adaptive16(root, mask, opts)
    model = corr.model(T, blocks)
    last = len(hist["states"]) - 1
    delta = 0.0
    for i in (last - 1, last):
        u = np.load(dest / f"u{i:03d}.npy").ravel()
        delta = max(delta, float(np.max(abs(T @ (T.T @ u) - u))))
    assert delta < 1e-10
    cost = perf_counter() - tic
    if not args.resume:
        hist["coordinates"] = T.shape[1]
        hist["phase_totals_s"].update(switch_s=cost, switch_max_change_mm=delta)
        save(root / "protocol.json", opts)
        save(dest / "history.json", hist)
    charge = (
        hist["phase_totals_s"]["switch_s"] if last + 1 == opts["prefix_length"] else 0.0
    )
    if args.resume:
        charge += cost
        hist["phase_totals_s"]["reconstruction_s"] = cost + hist["phase_totals_s"].get(
            "reconstruction_s", 0.0
        )
        save(dest / "history.json", hist)
    if opts.get("extra_levels"):
        levels = sorted(set(levels + opts["extra_levels"]))
    if opts.get("substeps", 1) > 1:
        levels = sorted(
            levels
            + [
                a + (b - a) * i / opts["substeps"]
                for a, b in zip(levels, levels[1:])
                if opts["dense_from"] <= a < opts.get("late_from", 0.5)
                for i in range(1, opts["substeps"])
            ]
        )
    print(
        "Initial model", T.shape, "switch", charge, "state transfer", delta, flush=True
    )
    models = [model]
    del model, blocks
    stream = advance(
        N,
        dest,
        T,
        [s for s in levels if s <= args.stop],
        resume=True,
        model_factory=lambda n: models.pop(),
        corrector=corr,
        restart_cost_s=charge,
    )
    del T
    for _ in stream:
        pass


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "adaptive16_run")
    p.add_argument("--reference", type=Path, default=TARGET)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop", type=float, default=0.50)
    p.add_argument("--budget", type=int, default=2400)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--sweeps", type=int, default=64)
    p.add_argument("--probe-tol", type=float, default=0.0015)
    p.add_argument("--roll", type=float, default=0.02)
    p.add_argument("--roll-distance", type=float, default=0.32)
    p.add_argument("--dense-from", type=float, default=0.4)
    p.add_argument("--dense-sweeps", type=int, default=128)
    p.add_argument("--dense-rank", type=int, default=6)
    p.add_argument("--dense-budget", type=int, default=3600)
    p.add_argument("--substeps", type=int, default=1)
    p.add_argument("--late-from", type=float, default=0.475)
    p.add_argument("--late-budget", type=int, default=3800)
    p.add_argument("--late-roll", type=float, default=0.035)
    p.add_argument("--late-trigger", type=float, default=0.5)
    p.add_argument("--late-distance", type=float, default=0.28)
    p.add_argument("--passes", type=int, default=3)
    p.add_argument("--repeat-from", type=float, default=0.50)
    p.add_argument(
        "--predict-first", action=argparse.BooleanOptionalAction, default=True
    )
    p.add_argument("--extra-levels", type=float, nargs="*", default=[0.4625])
    p.add_argument(
        "--ipc-threads",
        type=int,
        choices=[1, 4],
        default=1,
        help="Use one IPC thread to keep the order of force accumulation stable.",
    )
    args = p.parse_args()
    if (
        min(
            args.dense_sweeps,
            args.dense_rank,
            args.dense_budget,
            args.substeps,
            args.passes,
            args.late_budget,
        )
        < 1
        or not 0.275 <= args.dense_from <= args.late_from <= 0.5
        or not 0.275 < args.repeat_from <= 0.5
        or not 0.275 < args.late_trigger <= 0.5
        or args.late_distance <= 0
        or args.roll_distance <= 0
        or min(args.roll, args.late_roll) < 0
    ):
        p.error("Invalid late-stage settings")
    if min(args.sweeps, args.rank, args.budget) < 1 or not 0 <= args.probe_tol <= 0.01:
        p.error("Invalid adaptive parameters")
    if any(not 0.275 < s < 0.5 for s in args.extra_levels):
        p.error("Extra compression levels must follow initial contact and precede 50%")
    if not __debug__:
        p.error("Run without -O to keep trajectory checks enabled")
    ipc.set_num_threads(args.ipc_threads)
    solve(args)
