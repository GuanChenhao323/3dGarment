"""Retain the repair on other panels when native triangulation identifies a failed panel."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from prepare_localized_drape_cohort import link
from prepare_recovered_drapes import record_json
from probe_collapsed_seams import native_mesh


def rollback(raw, candidate, failure):
    if failure.get("error") != "DegenerateTrianglesError":
        return None
    fields = failure.get("detail", "").split("::")
    if len(fields) != 5 or fields[-1] != "panel contains degenerate triangles":
        return None
    name = fields[-2]
    original = raw["pattern"]["panels"]
    modified = candidate["pattern"]["panels"]
    if name not in original or name not in modified or original[name] == modified[name]:
        return None
    mixed = copy.deepcopy(candidate)
    mixed["pattern"]["panels"][name] = copy.deepcopy(original[name])
    return mixed, name


def run(a):
    roster = json.loads((a.study / "roster.json").read_text())
    if roster["config"] != hashlib.sha256(a.config.read_bytes()).hexdigest():
        raise ValueError("Native configuration differs")
    resolution = yaml.safe_load(a.config.read_text())["sim"]["config"][
        "resolution_scale"
    ]
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(a.out / "roster.json", roster)
    link(a.study / "ids.txt", a.out / "ids.txt")
    for gid in roster["selected"]:
        sid = gid.split("__")[-1]
        name = sid + "_specification.json"
        source = a.study / sid
        dest = a.out / sid
        dest.mkdir(exist_ok=True)
        link(source / "groups.json", dest / "groups.json")
        link(source / "raw", dest / "raw")
        results = a.out / "simulations" / sid
        results.mkdir(parents=True, exist_ok=True)
        for arm in ("native", "raw"):
            link(a.study / "simulations" / sid / arm, results / arm)
        raw = json.loads((source / "raw" / name).read_text())
        with TemporaryDirectory(dir=a.out) as temp:
            path = Path(temp) / name
            for arm in ("generator", "named_edges"):
                existing = source / arm / name
                spec = json.loads(existing.read_text())
                state = native_mesh(existing, resolution)
                if state["success"]:
                    link(source / arm, dest / arm)
                    link(a.study / "simulations" / sid / arm, results / arm)
                    continue
                item = rollback(raw, spec, state)
                if item is None:
                    raise ValueError(f"Unlocalized native failure: {state}")
                mixed, panel = item
                path.write_text(json.dumps(mixed))
                verified = native_mesh(path, resolution)
                if not verified["success"]:
                    raise ValueError(f"Rollback failed native assembly: {verified}")
                folder = dest / arm
                folder.mkdir(exist_ok=True)
                record_json(folder / name, mixed)
                record_json(
                    folder / "export.json",
                    {
                        "rejected_panel": panel,
                        "native_failure": state,
                        "parent": hashlib.sha256(existing.read_bytes()).hexdigest(),
                        "mesh": verified,
                    },
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "config", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
