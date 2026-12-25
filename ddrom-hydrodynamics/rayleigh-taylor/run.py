"""Run the Rayleigh–Taylor donors, training, online solves, and scoring."""

import argparse
import os
from pathlib import Path


def _stage(value):
    try:
        endpoint, count = map(int, value.split(":"))
        if min(endpoint, count) < 1:
            raise ValueError
    except ValueError as error:
        raise argparse.ArgumentTypeError("use END_FRAME:POSITIVE_STEPS") from error
    return endpoint, count


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    donors = commands.add_parser("donors", help="solve independent 1 × 1 FEM donor parents")
    donors.add_argument("--n", type=int, required=True, help="FEM cells per side")
    donors.add_argument("--dt", type=float, default=.00125)
    donors.add_argument("--seed", type=int, default=1047132)
    donors.add_argument("--workers", type=int, default=1)

    train = commands.add_parser("train", help="fit a constrained POD basis or shallow residual decoder")
    train.add_argument("--manifest", type=Path, required=True)
    train.add_argument("--family", choices=("pod", "autoencoder"), default="pod")
    train.add_argument("--tile", type=int, required=True, help="FEM cells per side of each training crop")
    train.add_argument("--rank", type=int, required=True, help="learned local rank in addition to the three analytic modes")
    train.add_argument("--scalar-weight", type=float, default=1.)
    train.add_argument("--correction-rank", type=int, default=12)
    train.add_argument("--hidden-width", type=int, default=12)
    train.add_argument("--density", type=float, default=.25)
    train.add_argument("--seed", type=int, default=318073)
    train.add_argument("--gradient-limit", type=float, default=8e-5)
    train.add_argument("--budgets", type=int, nargs="+", default=(350, 700, 1400))

    fem = commands.add_parser("fem", help="solve the 1 × 4 target using full FEM")
    fem.add_argument("--n", type=int, required=True, help="FEM cells per unit length")
    fem.add_argument("--dt", type=float, required=True)
    fem.add_argument("--family", choices=("fine_fem", "coarse_fem"), default="coarse_fem")
    fem.add_argument("--loads", choices=("numpy", "fused", "degree5", "orbit"), default="numpy")

    dd = commands.add_parser("dd", help="advance a donor-trained model on the 1 × 4 target")
    dd.add_argument("--model", type=Path, required=True, help="directory containing model.json and model.npz")
    dd.add_argument("--family", choices=("pod", "autoencoder"), default="pod")
    step = dd.add_mutually_exclusive_group(required=True)
    step.add_argument("--dt", type=float)
    step.add_argument("--schedule", type=_stage, nargs="+", help="END_FRAME:STEPS_PER_INTERVAL, with outputs every 0.1")
    dd.add_argument("--loads", choices=("numpy", "fused", "degree5", "orbit"), default="numpy")
    dd.add_argument("--trace", choices=("sparse", "ordered", "fourier"), default="fourier")

    score = commands.add_parser("score", help="compare a saved trajectory with the fine FEM reference")
    score.add_argument("--reference", type=Path, required=True, help="fine FEM output directory")
    score.add_argument("--candidate", type=Path, required=True, help="FEM or DD-FEM output directory")

    for command in (donors, fem, dd):
        command.add_argument("--horizon", type=float, default=6.)
    for command in (donors, train, fem, dd, score):
        command.add_argument("--output", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv=None):
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"

    args = parse_args(argv)
    from threadpoolctl import threadpool_limits

    from rtflow import study, train

    with threadpool_limits(1):
        if args.command == "donors":
            study.generate_donors(args.output, args.n, args.dt, args.seed, args.workers, args.horizon)
        elif args.command == "train":
            if min(args.tile, args.rank, args.correction_rank, args.hidden_width, *args.budgets) < 1:
                raise ValueError("Tile sizes, ranks, hidden width, and optimizer budgets must be positive")
            if args.family == "autoencoder":
                return train.run(args)
            study.train_pod(args)
        elif args.command == "fem":
            case = {**study.TARGET, "n": args.n, "dt": args.dt}
            result = study.solve_fem(args.output, case, args.horizon, args.family, args.loads)
            print(f"Full FEM online wall time {result['online_seconds']:.6g} s")
        elif args.command == "dd":
            result = study.solve_dd(args)
            print(f"DD-FEM online wall time {result['online_seconds']:.6g} s")
        else:
            report = study.score(args.reference, args.candidate, args.output)
            print(f"Online speedup {report['speedup']:.6g}×")
            for field in ("velocity", "vorticity", "concentration"):
                percent = 100. * report["errors"][field]["space_time_relative_l2"]
                print(f"{field} space–time error {percent:.6g}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
