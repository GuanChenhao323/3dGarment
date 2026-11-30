"""Repeat the four frozen drape conditions for the second precision diagnostic."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from prepare_recovered_drapes import record_json
from run_paired_drape import compute
from score_released_routed_seams import curve_distance, release_curves
from test_frozen_seam_memory import sha
from trace_draped_seams import extract_curves


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    ids = json.loads((args.native / "protocol.json").read_text())["ids"]
    if len(ids) != 1 or ids[0] != json.loads((args.rounded / "protocol.json").read_text())["ids"][1]:
        raise ValueError("Changed precision diagnostic roster")
    batch, body, sid = ids[0].split(":")[0].split("__")
    data = args.dataset / batch / body / sid
    args.config = data.parent / ("dataset_properties_" + body + ".yaml")
    release = data / (sid + "_sim.ply")
    result = json.loads((args.rounded / "5/native/result.json").read_text())
    original = json.loads((args.assembly / "position_5.json").read_text())
    src = extract_curves(Path(result["drape"]["final_mesh"]).parent, sid, include_rest=True)
    curves, failed = release_curves(data, sid, {j: src[j][0] for j in original["stitches"]})
    if failed or not curves:
        raise ValueError("Incomplete released seam correspondence")
    conditions = [(tag, study, arm, study / "5/specs" / arm / (sid + "_specification.json"))
                  for tag, study in (("rounded", args.rounded), ("native", args.native))
                  for arm in ("raw", "all_marks")]
    record_json(args.out / "protocol.json", dict(id=ids[0], config=sha(args.config),
                source=sha(Path(__file__)), release=sha(release),
                conditions={tag + "_" + arm: sha(spec) for tag, _, arm, spec in conditions}))
    rows = []
    for tag, study, arm, spec in conditions:
        dest = args.out / (tag + "_" + arm)
        r = compute(spec, release, dest, args)
        record_json(dest / "result.json", r)
        physical = r.get("drape", {})
        scores = r.get("distance")
        predicted = extract_curves(Path(physical["final_mesh"]).parent, sid) if physical else {}
        delta = [curve_distance(predicted[k], ref) for k, ref in curves.items() if k in predicted]
        rows.append(dict(precision=tag, arm=arm, static=physical.get("static"), body=physical.get("body_collisions"),
                         self_intersections=physical.get("self_collisions"), requested=len(curves), matched=len(delta),
                         local_mm=float(np.mean(delta)) if len(delta) == len(curves) else "",
                         surface_mm=(scores["candidate_to_reference"]["mean_mm"] +
                                     scores["reference_to_candidate"]["mean_mm"]) / 2 if scores else "",
                         failure=r.get("failure", "")))
        print(rows[-1], flush=True)
    with (args.out / "aggregate.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("native", "rounded", "assembly", "dataset", "out", "texture", "system-dir"):
        cli.add_argument("--" + k, required=True, type=Path)
    run(cli.parse_args())
