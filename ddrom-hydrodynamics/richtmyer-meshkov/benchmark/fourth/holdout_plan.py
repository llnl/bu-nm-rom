"""Resolve the portable fourth-case runtime seal and each worker's private source tree."""
from hashlib import file_digest
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT / "runs/rmi_pr_preflight/heldout"
METRICS = ("vorticity", "velocity", "density", "concentration",
           "mixing_layer_concentration", "interface_amplitude")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as fp:
        return file_digest(fp, "sha256").hexdigest()


def file_key(path):
    return path.resolve().relative_to(ROOT).as_posix()


def dump(path, data):
    with path.open("x") as fp:
        json.dump(data, fp, indent=2, allow_nan=False)
        fp.write("\n")


def locked(base, verify_all=True):
    lock = base / "lock.json"
    expected = os.environ["RMI_FOURTH_SHA256"]
    if sha(lock) != expected or (base / "lock.sha256").read_text().split()[0] != expected:
        raise ValueError("Modified replay lock")
    spec = read(lock)
    if verify_all:
        for name, digest in spec["sources"].items():
            path = ROOT / name
            if file_key(path) != name or sha(path) != digest:
                raise ValueError(f"Changed runtime dependency {name}")
    key = os.environ.get("RMI_ENDPOINT")
    if key:
        spec["endpoint_pair_orders"] = {key: spec["endpoint_pair_orders"][key]}
    return spec
