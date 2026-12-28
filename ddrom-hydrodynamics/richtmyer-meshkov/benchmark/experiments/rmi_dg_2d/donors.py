"""Generate independent smaller-domain DG parents for RMI tile training."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from fom import Config, solve


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def plan(seed, counts, width, horizon, mode, amplitude, frame_speed):
    splits = ("train", "validation", "test")
    nodes = iter(np.random.SeedSequence(seed).spawn(sum(counts)))
    result = []
    for split, count in zip(splits, counts, strict=True):
        for index in range(count):
            child = int(next(nodes).generate_state(1, dtype=np.uint64)[0])
            rng = np.random.default_rng(child)
            local_mode = mode or (index % 2 + 1)
            local_amplitude = amplitude * (5. / 3. if mode == 0 and local_mode == 2 else 1.)
            shock_position = .16 if frame_speed == 0. else .43 * width - .65
            interface_position = .67 if frame_speed == 0. else .43 * width
            config = Config(nx=round(96 * width), ny=96, width=width, height=1., final_time=horizon, frames=36,
                            mach=float(rng.uniform(1.27, 1.42)), density_left=1.,
                            density_right=float(rng.uniform(2.1, 2.9)), pressure=1.,
                            shock_x=shock_position + float(rng.uniform(0., .11)),
                            interface_x=interface_position + float(rng.uniform(0., .23)),
                            amplitude=local_amplitude * float(rng.uniform(.72, 1.28)), mode=local_mode,
                            phase=float(rng.uniform(-np.pi, np.pi)), gamma=1.4)
            key = f"{split}-{index + 1:02d}"
            result.append({"id": key, "split": split, "seed": child,
                           "config": asdict(config), "frame_speed": frame_speed, "path": f"{key}.npz"})
    return result


def generate(output, seed, counts, width, horizon, mode, amplitude, frame_speed):
    parents = plan(seed, counts, width, horizon, mode, amplitude, frame_speed)
    output.mkdir(parents=True)
    source = Path(__file__).resolve().parent
    sources = {name: digest(source / name) for name in ("donors.py", "fom.py", "dg_kernel.c", "comoving.py")
               if (source / name).is_file()}
    write(output / "plan.json", {"seed": seed, "parents": parents, "sources": sources})
    completed = []
    for parent in parents:
        if frame_speed:
            from comoving import contact_frame

            frame = contact_frame(frame_speed)
        else:
            frame = nullcontext()
        with frame:
            result = solve(Config(**parent["config"]))
        states, times = result["states"], result["times"]
        if not np.isclose(times[-1], parent["config"]["final_time"]) or not np.isfinite(states).all():
            raise ValueError(f"Incomplete parent {parent['id']}")
        path = output / parent["path"]
        np.savez(path, states=states.astype(np.float32), times=times)
        completed.append({**parent, "trajectory_sha256": digest(path), "saved_frames": len(times)})
        print(f"Saved {parent['id']} with {len(times)} samples through t={times[-1]:g}", flush=True)
    write(output / "manifest.json", {"seed": seed, "parents": completed, "sources": sources,
                                    "plan_sha256": digest(output / "plan.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=461811)
    parser.add_argument("--parents", type=int, nargs=3, default=(8, 2, 2), metavar=("TRAIN", "VALIDATION", "TEST"))
    parser.add_argument("--width", type=float, default=2.)
    parser.add_argument("--horizon", type=float, default=2.5)
    parser.add_argument("--mode", type=int, default=1, help="Use 0 to alternate single-mode 1 and 2 donors")
    parser.add_argument("--amplitude", type=float, default=.045)
    parser.add_argument("--frame-speed", type=float, default=0.)
    args = parser.parse_args()
    if min(args.parents) < 1 or args.seed < 0:
        parser.error("Use a positive number of parents per split and a nonnegative seed")
    if not np.isfinite(args.frame_speed) or round(96 * args.width) % 8:
        parser.error("Require a finite frame speed and a width compatible with 8 × 8 patches")
    generate(args.output, args.seed, args.parents, args.width, args.horizon, args.mode, args.amplitude, args.frame_speed)
