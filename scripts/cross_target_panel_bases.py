"""Localize 3D edit-response error to the two sewn panels or the rest of the garment."""

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import yaml
from prepare_recovered_drapes import record_json

CLEAN = "reference_base_reference_motion"
REPAIRED = "promotion_base_reference_motion"
MIXED = ("repaired_target_panels", "repaired_other_panels")


def combine(clean, repaired, target, method):
    a, b = clean["pattern"]["panels"], repaired["pattern"]["panels"]
    if (
        method not in MIXED
        or not target
        or not target < a.keys()
        or a.keys() != b.keys()
    ):
        raise ValueError("Expected a proper subset of target panels")
    if (
        clean["properties"] != repaired["properties"]
        or clean["pattern"]["stitches"] != repaired["pattern"]["stitches"]
    ):
        raise ValueError("Different seam assembly")
    out = deepcopy(clean)
    for name in a:
        for key in ("rotation", "translation"):
            if a[name].get(key) != b[name].get(key):
                raise ValueError("Different panel placement")
        if (name in target) == (method == MIXED[0]):
            out["pattern"]["panels"][name] = deepcopy(b[name])
    return out


def run(a):
    ids = (a.cross / "ids.txt").read_text()
    a.out.mkdir(parents=True, exist_ok=True)
    for gid in ids.splitlines():
        sid = gid.split("__")[-1]
        if a.action == "score":
            from trace_panel_edit_neighborhood import garment

            config = (
                hashlib.sha256(a.config.read_bytes()).hexdigest(),
                yaml.safe_load(a.config.read_text())["sim"]["config"][
                    "resolution_scale"
                ],
            )
            row = garment(
                a.out,
                a.study / "repeat",
                gid,
                (CLEAN, *MIXED, REPAIRED),
                config,
                reference_results=a.study / "simulations",
                method_results={m: a.cross / "simulations" for m in (CLEAN, REPAIRED)},
            )
            record_json(a.out / sid / "panel_neighborhood.json", row)
            continue
        for step in (0, 5):
            spec = f"{sid}_specification.json"
            dirs = [a.cross / sid / f"{m}_{step}" for m in (CLEAN, REPAIRED)]
            docs = [json.loads((d / spec).read_text()) for d in dirs]
            ref, repaired = [json.loads((d / "export.json").read_text()) for d in dirs]
            if (
                any(
                    ref[k] != repaired[k]
                    for k in (
                        "id",
                        "short",
                        "long",
                        "stitch",
                        "delta_mm",
                        "motion_source",
                    )
                )
                or ref["motion_source"] != "reference"
            ):
                raise ValueError(
                    "Expected the same seam, request and edit displacement"
                )
            target = {ref[k][0] for k in ("short", "long")}
            for mode in MIXED:
                d = a.out / sid / f"{mode}_{step}"
                d.mkdir(parents=True, exist_ok=True)
                record_json(d / spec, combine(*docs, target, mode))
                record_json(
                    d / "export.json",
                    {**ref, "method": mode, "target_panels": sorted(target)},
                )
    if a.action == "prepare":
        roster = a.out / "ids.txt"
        if roster.exists() and roster.read_text() != ids:
            raise ValueError("Changed roster")
        if not roster.exists():
            roster.write_text(ids)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "score"))
    for key in ("study", "cross", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--config", type=Path)
    args = p.parse_args()
    if args.action == "score" and not args.config:
        p.error("Scoring requires the native simulation configuration")
    run(args)
