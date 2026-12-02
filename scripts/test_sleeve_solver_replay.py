"""Replay the seven public cuts and known-intent CAD actions under an isolated numerical stack."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
import yaml
from check_cap_reach_on_repair import score
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from probe_cap_anchor_ambiguity import max_difference

from sewable.core.pattern import load_garmentcode


def replay(a):
    reg = read(a.registry)
    with a.scores.open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["method"] == "transferred" and r["selected"] == "1"
        ]
    if len(rows) != 7 or len({r["rank"] for r in rows}) != 7:
        raise ValueError("Wrong registered roster")
    for r in rows:
        gid = reg["cases"][int(r["rank"]) - 1]
        folder = a.dataset.joinpath(*gid.split("__"))
        sid = folder.name
        spec = folder / (sid + "_specification.json")
        design = folder / (sid + "_design_params.yaml")
        if (
            digest(spec) != reg["native"][gid]["spec_hash"]
            or digest(design) != reg["native"][gid]["design_hash"]
        ):
            raise ValueError("Released input changed")
        truth = float(r["ratio"])
        arm = (
            10
            * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
                "body"
            ]["arm_length"]
        )
        actual = load_garmentcode(read(spec))
        generated = load_garmentcode(native_spec(gid, folder, None))
        target = load_garmentcode(native_spec(gid, folder, truth * 1.1))
        with TemporaryDirectory(dir=a.output.parent) as tmp:
            received, first, second = [
                Path(tmp) / (name + ".json") for name in ("received", "repair", "edit")
            ]
            received.write_text(json.dumps(native_spec(gid, folder, 1.2)))
            edit_file(received, first, arm, truth, absolute=True)
            edit_file(first, second, arm, 1.1)
            repair = read(first)
            error, ok = score(repair, actual)
            edit, ok2 = score(read(second), target)
        yield {
            "rank": r["rank"],
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "draft_mm": max_difference(generated, actual),
            "repair_mm": error,
            "edit_mm": edit,
            "editor_to_own_target_mm": max_difference(
                load_garmentcode(repair), generated
            ),
            "joint": int(ok and ok2),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("registry", "dataset", "scores", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    rows = list(replay(a))
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
