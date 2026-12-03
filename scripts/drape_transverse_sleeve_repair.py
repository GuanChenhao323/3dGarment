"""Drape the executed repair twice on the paired garment with four contact-free target observations."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from assemble_transverse_sleeve_decisions import specification_key
from calibrate_full_sleeve_edges import ordered_curves
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from measure_front_edit_disagreement import file_functions
from prepare_recovered_drapes import record_json
from restore_marked_sleeve_curves import cap_refs
from run_paired_drape import compute
from score_released_routed_seams import curve_distance, registered_curves
from trace_draped_seams import read_obj

from sewable.core.pattern import load_garmentcode


def read_seams(spec, final, res, tmp):
    pat = load_garmentcode(spec)
    roles = {}
    for name, (_, i) in cap_refs(pat).items():
        panel = pat.panels[name]
        roles[name] = (
            name,
            len(panel.edges) - 1 - i if panel.meta.get("reversed") else i,
        )
    return read_tracks(spec, final, res, tmp, roles)


def read_tracks(spec, final, res, tmp, roles):
    sid = final.name.removesuffix("_sim.obj")
    path = tmp / (sid + "_specification.json")
    path.write_text(json.dumps(spec))
    knots = ordered_curves(path, res, roles)
    box, rf = read_obj(final.with_name(sid + "_boxmesh.obj"))
    target, ff = read_obj(final)
    if len(box) != len(target) or not np.array_equal(rf, ff):
        raise ValueError("Drape lost material connectivity")
    edges = {
        tuple(sorted(edge)) for ids in ((0, 1), (1, 2), (2, 0)) for edge in rf[:, ids]
    }
    curves, miss = registered_curves(box, target, edges, knots)
    if miss or set(curves) != set(roles):
        raise ValueError(f"Incomplete material edge trace: {miss}")
    return curves


def run(a):
    a.output.mkdir(exist_ok=True, parents=True)
    a.references = a.root / "references"
    a.fields = a.root / "midpoint_replication/fields"
    reg = read(a.fields / "protocol.json")
    images = a.root / "images/summary.json"
    if (digest(images), digest(a.config), digest(a.texture)) != (
        reg["images"],
        reg["config"],
        reg["texture"],
    ):
        raise ValueError("Changed simulation library")
    with a.decisions.open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["source"] == "geo_surface" and r["decoder"] == "binary"
        ]
    eligible = [
        rank
        for rank in range(1, 5)
        if len(rs := [r for r in rows if int(r["rank"]) == rank]) == 4
        and all(
            r["static"] == "1" and r["self_contacts"] == r["body_contacts"] == "0"
            for r in rs
        )
    ]
    if eligible != [2]:
        raise ValueError("The registered contact-free selection changed")
    rank = eligible[0]
    if any(
        float(r["truth"]) != float(r["choice"]) for r in rows if int(r["rank"]) == rank
    ):
        raise ValueError("The selected decisions changed")
    gid = reg["cases"][rank - 1]
    sid = gid.split("__")[-1]
    snapshot = read(images)[gid]["renders"]
    outputs, _ = file_functions(a, gid)
    cut = outputs(1.0)[0]
    path = a.output / (sid + "_specification.json")
    record_json(path, cut)
    res = yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"]
    record_json(
        a.output / "protocol.json",
        {
            "rank": rank,
            "id": gid,
            "cut": digest(path),
            "decisions": digest(a.decisions),
            "solver": digest(a.config),
            "system": digest(a.system_dir / "system.json"),
            "texture": digest(a.texture),
            "script": digest(Path(__file__)),
            "target": "plain",
            "repeats": 2,
        },
    )
    curves = {}
    statuses = {}
    for arm in ("plain", "gather", "executed"):
        source = (
            cut if arm == "executed" else read(a.references / sid / arm / path.name)
        )
        if arm == "gather" and specification_key(source) != specification_key(
            outputs(1.2)[0]
        ):
            raise ValueError("Keep candidate does not match existing gather simulation")
        for repeat in (0, 1):
            if arm == "executed":
                dest = a.output / str(repeat)
                outcome = compute(path, None, dest, a)
                record_json(dest / "result.json", outcome)
                if outcome.get("failure"):
                    statuses[arm, repeat] = {"failure": outcome["failure"]}
                    continue
            else:
                outcome = read(a.references / sid / arm / str(repeat) / "result.json")
                if outcome["protocol"]["spec_sha256"] != digest(
                    a.references / sid / arm / path.name
                ) or outcome["protocol"]["config_sha256"] != digest(a.config):
                    raise ValueError("Different simulated reference")
            cloth = outcome["drape"]
            final = Path(cloth["final_mesh"])
            if (
                arm != "executed"
                and digest(final) != snapshot[arm + str(repeat)]["mesh"]
            ):
                raise ValueError("Reference surface changed")
            with TemporaryDirectory(dir=a.output) as tmp:
                curves[arm, repeat] = read_seams(source, final, res, Path(tmp))
            statuses[arm, repeat] = {
                k: cloth[k]
                for k in ("static", "self_collisions", "body_collisions", "frame")
            }
    results = []
    for arm in ("plain", "gather", "executed"):
        for i in (0, 1):
            ref = curves["plain", 1 - i]
            pred = curves.get((arm, i))
            results.append(
                {
                    "arm": arm,
                    "repeat": i,
                    "reference_repeat": 1 - i,
                    **statuses[arm, i],
                    "mean_cap_mm": None
                    if pred is None
                    else np.mean([curve_distance(pred[n], v) for n, v in ref.items()]),
                }
            )
    record_json(a.output / "summary.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "root",
        "dataset",
        "config",
        "texture",
        "system_dir",
        "decisions",
        "output",
    ):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    a.idle_card = True
    run(a)
