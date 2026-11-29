"""Intervene on the avatar pose in the native program, retaining matched flat paper patterns."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from compare_cap_placement_rules import assess
from compare_pose_clearance import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_cap_placement_evidence import alignment, program_twins
from probe_program_cap_ambiguity import canonical, declared
from transfer_sleeve_witnesses import cap_edges


def trial(row, model, expected, parent, cuts, median, data):
    results = {}
    for delta in (0, -10, 10):
        plain, pg, pos, gg, neg = program_twins(row, data, pose_delta=delta, require_exact=False)
        flat = canonical(pos, False)
        plain_flat = canonical(plain, False)
        if delta == 0:
            origin = flat, plain_flat
        if (flat, plain_flat) != origin or flat != canonical(neg, False):
            results[str(delta)] = {"excluded": "changed flat geometry"}
            continue
        e = cap_edges(flat)["left", "f"]
        g = declared(pos, gg, e)
        if declared(plain, pg, e)[:1] != ["seam_equal"] or g[:3] != ["gather", list(e[0]), list(e[1])] or abs(g[3] - 1.2) > 1e-4:
            results[str(delta)] = {"excluded": "changed declaration"}
            continue
        x = np.array([alignment(canonical(v)) for v in (pos, neg)])
        d = np.linalg.norm(x, axis=1)
        gap = expected + delta
        predictions = {
            "logistic": ((x - model["center"]) / model["scale"]) @ model["weights"] + model["bias"] > 0,
            "distance": d <= cuts["distance"],
            "pose_gap": np.abs(d - gap) <= cuts["pose_gap"],
            "pose_normalized_distance": d - gap + median <= cuts["distance"],
        }
        decisions = {k: v.astype(int).tolist() for k, v in predictions.items()}
        if delta == 0 and (any(decisions[k] != parent[k] for k in ("logistic", "distance", "pose_gap"))
                           or not np.isclose(expected, median) or decisions["pose_normalized_distance"] != parent["distance"]):
            raise ValueError("Original pose decisions or common source pose changed")
        results[str(delta)] = {"gap_mm": gap, "distance_mm": d.tolist(), "decisions": decisions}
    return results


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    m = read(a.placement / "model.json")
    p = read(a.frozen / "protocol.json")
    ctl = read(a.frozen / (a.split + ".json"))
    if (p["training_model"] != digest(a.placement / "model.json")
            or ctl["placement"] != digest(a.placement / "test.json")
            or ctl["cohort"] != digest(a.cohort / "summary.json")):
        raise ValueError("Different placement trial")
    record_json(a.out / "protocol.json", {
        "source": digest(Path(__file__)), "placement_rule": digest(a.frozen / "protocol.json"),
        "original": digest(a.frozen / (a.split + ".json")), "pose_delta_degrees": [0,-10,10],
        "endpoint": "both labels correct at fixed flat CAD and verified native program intentions",
    })
    counts = {}
    for gid, original in ctl["rows"].items():
        name = gid.split("__")[-1] + ".json"
        file = a.out / name
        if not file.exists():
            rec = trial(read(a.cohort / name), m, original["expected_gap_mm"], original["decisions"],
                        p["cut_mm"], p["median_train_gap_mm"], a.dataset)
            record_json(file, {"id": gid, "poses": rec})
        r = read(file)
        if r["id"] != gid:
            raise ValueError("Different cached design")
        for pose, result in r["poses"].items():
            bucket = counts.setdefault(pose, {"excluded": Counter(), "methods": {}})
            if "excluded" in result:
                bucket["excluded"][result["excluded"]] += 1
                continue
            for method, v in result["decisions"].items():
                scores = bucket["methods"].setdefault(method, Counter())
                scores.update(assess(np.array([v])))
                scores["eligible"] += 1
    record_json(a.out / "summary.json", counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("placement","frozen","cohort","dataset","out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--split", choices=["first","second","third"], required=True)
    run(p.parse_args())
