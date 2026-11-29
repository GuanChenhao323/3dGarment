"""Trace each automatic 2D cap repair to the same pair of material edges in native drapes."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from drape_restored_caps import digest, material
from prepare_recovered_drapes import record_json
from trace_alternative_material_edges import distance


def get_record(base, sid, arm, pf, config):
    r = json.loads((base / sid / arm / "result.json").read_text())
    if (
        r["protocol"]["spec_sha256"],
        r["protocol"]["config_sha256"],
        r["protocol"]["arm"],
    ) != (pf[arm]["sha256"], config[0], arm):
        raise ValueError("Mismatched CAD or physics")
    return r


def trace(a):
    targets = json.loads(a.roster.read_text())
    pf = json.loads((a.variants / "preflight.json").read_text())
    scores = json.loads(a.material.read_text())
    config = (
        digest(a.config),
        yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"],
    )
    paths = {"first": a.first}
    if a.repeat:
        paths["repeat"] = a.repeat
    rows = {}
    for rid in targets["ids"]:
        gid = rid.removesuffix(":geo2con")
        sid = gid.split("__")[-1]
        with (a.repairs / (sid + "_broad.json")).open() as f:
            r = json.load(f)
        if r["id"] != rid:
            raise ValueError("Different repaired design")
        geom = pf[gid]
        edges = [tuple(e) for e in geom["raw"]["target"]]
        records = {}
        values = {}
        for label, path in paths.items():
            cache = {}
            for arm in ("pristine", "raw", "mixture"):
                rec = get_record(path, sid, arm, geom, config)
                if rec["protocol"]["id"] != gid:
                    raise ValueError("Different native design")
                records[label, arm] = rec
                if rec.get("failure"):
                    continue
                # Identical geometries can be reused within a run; independent runs stay separate.
                key = rec["drape"]["final_mesh"]
                if key not in cache:
                    cache[key] = material(rec, config, edges)
                values[label, arm] = cache[key]
        m = r["arms"]["mixture"]
        row = {
            "moved": m["max_move_mm"] > 0.1,
            "max_move_mm": m["max_move_mm"],
            "broken": r["broken"],
            "recovered": m["recovered"],
            "lost": m["lost"],
            "untouched_over_1mm": m["untouched_over_1mm"],
            "views": {},
            "material": {},
        }
        for label in paths:
            item = {}
            for arm in ("raw", "mixture"):
                rec = records[label, arm]
                if rec.get("failure"):
                    item[arm] = {"failure": rec["failure"]}
                    continue
                item[arm] = {
                    k: rec["drape"][k]
                    for k in ("static", "self_collisions", "body_collisions")
                }
                item[arm]["surface_error_mm"] = (
                    sum(
                        rec["distance"][k]["mean_mm"]
                        for k in ("candidate_to_reference", "reference_to_candidate")
                    )
                    / 2
                )
            row["views"][label] = item
            for origin in paths:
                if not all(
                    k in values
                    for k in ((label, "raw"), (label, "mixture"), (origin, "pristine"))
                ):
                    continue
                diff = {}
                for arm in ("raw", "mixture"):
                    x = [
                        distance(u, v)
                        for u, v in zip(values[label, arm], values[origin, "pristine"])
                    ]
                    if label == origin == "first" and not np.allclose(
                        x, scores[gid][arm]["chord_rms_vs_pristine"], atol=1e-10, rtol=0
                    ):
                        raise ValueError("Previous material endpoint differs")
                    diff[arm] = x
                delta = np.array(diff["mixture"]) - diff["raw"]
                pairs = delta.reshape(4, 2).mean(axis=1)
                row["material"][label + "_vs_" + origin] = {
                    "errors": diff,
                    "delta_per_join": pairs.tolist(),
                    "mean_delta": float(pairs.mean()),
                    "delta_on_recovered": [float(pairs[i]) for i in m["recovered"]],
                }
        rows[gid] = row
    record_json(
        a.out,
        {
            "source": digest(Path(__file__)),
            "roster": digest(a.roster),
            "reference": digest(a.material),
            "runs": list(paths),
            "cases": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("roster", "variants", "material", "first", "config", "repairs", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--repeat", type=Path)
    trace(p.parse_args())
