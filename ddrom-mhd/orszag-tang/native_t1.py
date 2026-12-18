"""Prepare t=1 native MHD cases and separate evolution-only timings."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import re
import subprocess
import time

import numpy as np

from vortex_native import NativeCase, input_file
from ot_baselines import prolong
from run_vortex_tiled import stats


def case(root, i, n=512):
    return NativeCase(root/f"grid{n}", 1, i, n, frames=101)


def generate(binary, root, i, n):
    ref = case(root, i, n)
    if not ref.folder.exists():
        ref.generate(binary)
    ref.check_initial()
    print(i, n, "reference", sum(map(len, ref.intervals())), flush=True)


def timed(binary, root, i, n, repeats):
    ref = case(root, i, n)
    folder = root/f"timing{n}"/str(i)
    folder.mkdir(parents=True, exist_ok=True)
    deck = input_file(1, n, pair=ref.tiles[0, 0], frames=101).split("<output1>")[0]
    (folder/"in").write_text(deck)
    for k in range(repeats):
        log = folder/f"run{k}.log"
        if not log.exists():
            result = subprocess.run([binary.resolve(), "-i", "in"], cwd=folder,
                                    stdout=subprocess.PIPE, text=True, check=True)
            log.write_text(result.stdout)
        print(i, n, "timing", k, flush=True)


def measure(root, i, n, repeats):
    ref, coarse = case(root, i), case(root, i, n)
    dt = np.concatenate(coarse.intervals())
    q = coarse.model.to_fom_state(coarse.frame(100))
    samples, transfer = [], []
    for k in range(repeats):
        text = (root/f"timing{n}"/str(i)/f"run{k}.log").read_text()
        times = re.findall(r"^cycle=\d+ time=(\S+) dt=(\S+)", text, re.M)
        np.testing.assert_allclose(np.array(times[:-1], float)[:, 1], dt, rtol=1e-11, atol=1e-14)
        np.testing.assert_allclose(float(times[-1][0]), 1., rtol=0, atol=1e-12)
        samples.append(float(re.search(r"cpu time used\s*=\s*(\S+)", text)[1]))
        start = time.process_time()
        state = prolong(q, 512//n) if n < 512 else q
        transfer.append(time.process_time()-start if n < 512 else 0.)
    metrics = stats(ref.model, ref.model.from_fom_state(state), ref.frame(100))
    row = dict(name=f"Athena++ {n}", family="Athena++", case=i, steps=len(dt),
               cpu=float(np.median(np.array(samples)+transfer)), samples=samples,
               transfer=transfer, status="ok" if metrics["admissible"] else "failed", **metrics)
    return row


def run(binary, root, workers, repeats, tests, train):
    jobs = []
    with ThreadPoolExecutor(workers) as pool:
        for n in (512, 64, 128, 256):
            for i in tests:
                jobs.append(pool.submit(generate, binary, root, i, n))
                jobs.append(pool.submit(timed, binary, root, i, n, 1 if n == 512 else repeats))
        for i in train:
            jobs.append(pool.submit(generate, binary, root, i, 512))
        for job in jobs:
            job.result()
    rows = []
    for i in tests:
        for n in (512, 64, 128, 256):
            row = measure(root, i, n, 1 if n == 512 else repeats)
            if n == 512:
                base = row["cpu"]
            row["speedup"] = base/row["cpu"]
            print(row, flush=True)
            rows.append(row)
    (root/"native.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/t1"))
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--tests", nargs="+", type=int, default=[24, 79])
    parser.add_argument("--train", nargs="*", type=int, default=[])
    run(**vars(parser.parse_args()))
