"""Reload paired DD forecasts and check the physical graph tangent at full resolution."""
import argparse
import json
from pathlib import Path

import numpy as np

from vortex_native import NativeCase, SAVE_DT
from ot_graph import GraphProjection
from ot_labels import AUTOENCODER, display_name, forecast_file
from run_vortex_tiled import stats
from run_ot_pareto import models, summarize


def tangent_error(projection, z):
    """Centered difference of the VL2 trial-state residual, with old state and dt fixed."""
    graph = projection.graph
    blocks = z.reshape(-1, graph.rank)
    direction = np.random.default_rng(512).normal(size=blocks.shape)*graph.scale
    _, jac = graph.lift(blocks, jacobian=True)
    lifted = projection.tangent(jac, direction)
    rom = projection.rom
    jv = rom.decode_global(lifted.ravel()) - rom.reference
    h = 1e-5
    plus = projection.decode(z+h*direction.ravel())
    minus = projection.decode(z-h*direction.ravel())
    fd = (plus-minus).ravel()/(2*h)
    return float(np.linalg.norm(fd-jv)/np.linalg.norm(jv))


def verify(folder, root, model_dir):
    study = json.loads((folder/"study.json").read_text())
    if summarize(study["forecasts"], study["tests"]) != study["summary"]:
        raise ValueError("Recomputed Pareto summary differs")
    checks = []
    for row in study["forecasts"]:
        if row["family"] == "Athena++" or row["status"] != "ok":
            continue
        i, p, r = row["case"], row["patch"], row["rank"]
        basis, graph = models(model_dir or folder/"models", p, r, study["tests"])
        if graph.meta != study["models"][str(p)]:
            raise ValueError("Model differs from the experiment record")
        case = NativeCase(root, 1, i, 512, p, 101)
        m = case.model
        projection = GraphProjection(m, case.frame(0), basis, graph)
        family = display_name(row["family"])
        with np.load(forecast_file(folder, family, i, p, r, reading=True), allow_pickle=False) as data:
            z = data["z"]
        result = dict(case=i, method=family, patch=p, rank=r)
        if family == AUTOENCODER:
            q = projection.decode(z)
            err = tangent_error(projection, z)
            if not err < 1e-7:
                raise ValueError(f"Graph tangent error {err:.3e}")
            result["tangent_relative_error"] = err
        else:
            q = projection.linear.rom.decode_global(z).reshape(m.shape)
        truth = case.frame(round(row["time"]/SAVE_DT))
        fields = stats(m, q, truth)
        for key, value in fields.items():
            np.testing.assert_allclose(value, row[key], rtol=1e-10, atol=1e-12)
        result.update(fields)
        checks.append(result)
    if not checks:
        raise ValueError("No completed forecasts to verify")
    (folder/"verification.json").write_text(json.dumps(checks, indent=2, allow_nan=False)+"\n")
    errors = [item["tangent_relative_error"] for item in checks if "tangent_relative_error" in item]
    print(f"Verified {len(checks)} forecast states and {len(errors)} graph tangents")
    if errors:
        print(f"Maximum relative tangent error {max(errors):.3e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("results/pareto"))
    parser.add_argument("--root", type=Path, default=Path("results/vortex512"))
    parser.add_argument("--model-dir", type=Path, help="Defaults to FOLDER/models")
    verify(**vars(parser.parse_args()))
