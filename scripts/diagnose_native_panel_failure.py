"""Diagnose a native mesh failure by reciprocal, topology-preserving panel swaps."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from prepare_recovered_drapes import record_json
from probe_collapsed_seams import native_mesh


def interventions(clean, damaged, panel):
    a, b = [spec["pattern"]["panels"][panel] for spec in (clean, damaged)]
    if [e["endpoints"] for e in a["edges"]] != [
        e["endpoints"] for e in b["edges"]
    ] or clean["pattern"]["stitches"] != damaged["pattern"]["stitches"]:
        raise ValueError("Panel or sewing topology differs")
    singles = {e for x in a["edges"] for e in x["endpoints"]}
    yield "clean", clean
    yield "damaged", damaged
    for base, donor, label in ((damaged, a, "restore"), (clean, b, "transplant")):
        sample = copy.deepcopy(base)
        sample["pattern"]["panels"][panel] = copy.deepcopy(donor)
        yield label + "_panel", sample
        # A sub-5 mm endpoint chord can invert while both endpoints move only
        # a few millimetres. Prespecify selection by clean geometry alone.
        points = np.array(a["vertices"], dtype=float)
        short = [
            tuple(e["endpoints"])
            for e in a["edges"]
            if 10
            * np.linalg.norm(points[e["endpoints"][0]] - points[e["endpoints"][1]])
            <= 5
        ]
        for i in sorted(singles):
            if any(i in edge for edge in short):
                sample = copy.deepcopy(base)
                sample["pattern"]["panels"][panel]["vertices"][i] = donor["vertices"][i]
                yield f"{label}_vertex_{i}", sample
        for i, j in short:
            sample = copy.deepcopy(base)
            for k in (i, j):
                sample["pattern"]["panels"][panel]["vertices"][k] = donor["vertices"][k]
            yield f"{label}_ends_{i}_{j}", sample


def run(a):
    clean, damaged = [json.loads(x.read_text()) for x in (a.clean, a.damaged)]
    if a.clean.name != a.damaged.name:
        raise ValueError("Different native garment names")
    resolution = yaml.safe_load(a.config.read_text())["sim"]["config"][
        "resolution_scale"
    ]
    protocol = {
        k: hashlib.sha256(getattr(a, k).read_bytes()).hexdigest()
        for k in ("clean", "damaged", "config")
    }
    protocol.update(
        panel=a.panel,
        resolution=resolution,
        source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(a.out / "protocol.json", protocol)
    results = {}
    for name, spec in interventions(clean, damaged, a.panel):
        out = a.out / (name + ".json")
        if not out.exists():
            with TemporaryDirectory(dir=a.out) as directory:
                path = Path(directory) / a.clean.name
                path.write_text(json.dumps(spec))
                result = native_mesh(path, resolution)
            record_json(out, result)
        results[name] = json.loads(out.read_text())
    record_json(a.out / "summary.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("clean", "damaged", "config", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--panel", required=True)
    run(parser.parse_args())
