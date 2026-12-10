"""Screen rank, quadrature budget and time step. Reserve a second drive for validation."""

import json
from pathlib import Path

import numpy as np

from vascular_flow import Solver, balance, errors, pulse, train, tree


def main():
    out = Path("runs")
    out.mkdir(exist_ok=True)
    net = tree()
    t = np.arange(1, 481) / 160
    inlet = pulse(t)
    reference = Solver(net, 256, 1 / 160).run(inlet, 4)
    rows = []
    for rank, budget in [
        (2, 6),
        (3, 6),
        (3, 8),
        (3, 10),
        (3, 12),
        (4, 10),
        (6, 16),
        (10, 36),
    ]:
        B, rule = train(256, rank, budget)
        for stride in (1, 2, 4):
            model = Solver(net, 256, stride / 160, B, rule)
            result = model.run(inlet[stride - 1 :: stride], 4 // stride)
            rows.append(
                {
                    "rank": rank,
                    "budget": budget,
                    "samples": len(rule[0]),
                    "stride": stride,
                    "errors": errors(net, reference, result),
                }
            )
    report = {"screen": rows}
    # Check every time step under the benchmark and a separate modulated inlet.
    model = Solver(net, 256, 1 / 160, *train(256))
    for name, values in [
        ("original", inlet),
        ("modulated", 1.15 * pulse(1.25 * t) * (1 + 0.12 * np.sin(4 * np.pi * t))),
    ]:
        ref = Solver(net, 256, 1 / 160).run(values)
        pred = model.run(values)
        row = {
            "errors": errors(net, ref, pred),
            "max_fork_imbalance": float(balance(pred[0])),
        }
        assert max(row["errors"].values()) < 0.01 and row["max_fork_imbalance"] < 1e-10
        report[name] = row
        del ref, pred
    (out / "study.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["original"], report["modulated"])


if __name__ == "__main__":
    main()
