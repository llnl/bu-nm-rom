"""Build and run the frozen Richtmyer–Meshkov benchmark from a clean checkout."""

import argparse
from dataclasses import replace
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
BUNDLE = HERE / "benchmark"
PLAN = BUNDLE / "case.json"
MODULES = (
    "runs/rmi_pr_preflight/heldout",
    "experiments/rmi_dg_2d",
    "runs/rmi_dg_fine_20261225",
    "runs/rmi_dg_eqp_20261225",
    "runs/rmi_dg_eqp2",
    "runs/rmi_dg_eqp3",
)
THREAD_LIMITS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def read_plan():
    spec = json.loads(PLAN.read_text())
    for relative, expected in spec["source_sha256"].items():
        source = (BUNDLE / relative).resolve()
        if not source.is_relative_to(BUNDLE):
            raise ValueError(f"Source path escapes benchmark: {relative}")
        with source.open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Source hash mismatch: {relative}")
    return spec


def smoke(campaign, spec):
    import numpy as np

    cfg = replace(campaign.fom.Config(**spec["config"]), final_time=.10, frames=3)
    ref, q_dg, times, _, _ = campaign.fine_fp32.solve(cfg, PLAN)
    assert campaign.valid(ref)
    np.testing.assert_array_equal(times, [0., .05, .10])
    records = {}
    for entry in spec["methods"]:
        if not entry["id"].startswith("c18-r68-"):
            continue
        driver = campaign.driver(entry["driver"])
        scratch, native, command = campaign.build(entry["driver"], entry["source"])
        model = campaign.patch(entry["family"], entry["rank"])
        trial = SimpleNamespace(**entry["settings"], family=entry["family"],
                                tag=entry["id"], check=False)
        code, result, times, budget, steps, _, receipt, _ = driver.calculate(
            trial, native, cfg, model
        )
        assert code == 0 and result.shape == q_dg.shape
        assert campaign.valid(campaign.state_stats(result, cfg.gamma))
        assert np.isfinite(budget).all() and receipt.retries == 0
        np.testing.assert_allclose(steps.sum(), cfg.final_time, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(result[:, :96], result[:, 96:])
        np.testing.assert_array_equal(times, [0., .05, .10])
        discrepancy = np.linalg.norm(result - q_dg) / np.linalg.norm(q_dg)
        assert discrepancy < .01, (entry["family"], discrepancy)
        records[entry["family"]] = dict(relative_difference=float(discrepancy),
                                        steps=len(steps), command=command,
                                        native_library=str(native.__module__),
                                        native_symbol=native.__name__)
    assert set(records) == {"pod", "autoencoder"}
    print(json.dumps(dict(dg_steps=ref["step_count"], reduced=records), indent=2))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_subparsers(dest="mode", required=True)
    mode.add_parser("smoke", help="Run all three native solvers through t = 0.1")
    mode.add_parser("compile", help="Build the frozen reduced kernels")
    sweep = mode.add_parser("sweep", help="Replay the frozen held-out campaign through t = 5.2")
    sweep.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()

    for key in THREAD_LIMITS:
        os.environ[key] = "1"
    sys.path[:0] = [str(BUNDLE / part) for part in MODULES]
    import campaign

    spec = read_plan()
    if args.mode == "smoke":
        smoke(campaign, spec)
    elif args.mode == "compile":
        for entry in spec["methods"]:
            campaign.build(entry["driver"], entry["source"])
        print(f"Built {campaign.build.cache_info().misses} native kernels")
    else:
        output = args.output.resolve()
        output.mkdir(parents=True)
        (output / "frozen.json").write_bytes(PLAN.read_bytes())
        campaign.P = output
        campaign.RESULTS = output / "measurements"
        campaign.REFERENCE = campaign.RESULTS / "fine"
        with patch.object(campaign, "verify", read_plan), patch.object(campaign, "override", patch.object):
            campaign.main()


if __name__ == "__main__":
    main()
