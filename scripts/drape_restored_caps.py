"""Drape newly meshable, corrected exports and measure their nominated sew lines."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml

from prepare_recovered_drapes import record_json
from run_paired_drape import compute
from trace_alternative_material_edges import distance, extract


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def material(record, config, edges):
    proto = record["protocol"]
    if proto["config_sha256"] != config[0]:
        raise ValueError("Mismatched native configuration")
    rec = {
        **record,
        "protocol": {
            **proto,
            "spec": proto["spec_sha256"],
            "config": proto["config_sha256"],
        },
    }
    values = extract(rec, config, edges, {}, False)
    return [values[e][0]["chords_per_rest_length"] for e in edges]


def run(a):
    correction = json.loads((a.correction / "summary.json").read_text())
    pre = json.loads(a.preflight.read_text())
    cfg = (
        digest(a.config),
        yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"],
    )
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "preflight": digest(a.preflight),
            "correction": digest(a.correction / "summary.json"),
            "config": cfg[0],
            "scope": "all changed exports that recovered a native mesh",
        },
    )
    summary = {}
    for gid, pf in pre.items():
        batch, body, sid = gid.split("__")
        cache = {}
        for arm, row in correction[sid].items():
            if (
                not row["changed"]
                or row["base"]["success"]
                or not row["result"]["success"]
            ):
                continue
            original = json.loads((a.baseline / sid / arm / "result.json").read_text())
            clean = json.loads((a.baseline / sid / "pristine/result.json").read_text())
            if (
                original["protocol"]["spec_sha256"] != pf[arm]["sha256"]
                or not original.get("failure")
                or clean["protocol"]["id"] != gid
                or clean["protocol"]["spec_sha256"] != pf["pristine"]["sha256"]
            ):
                raise ValueError("Unmatched failed baseline or pristine control")
            path = a.correction / sid / arm / (sid + "_specification.json")
            sig = digest(path)
            folder = a.out / sid / arm
            folder.mkdir(exist_ok=True, parents=True)
            proto = {"id": gid, "arm": arm, "spec_sha256": sig, "config_sha256": cfg[0]}
            file = folder / "result.json"
            if not file.exists():
                if sig in cache:
                    result = {
                        **cache[sig],
                        "same_geometry_as": cache[sig]["protocol"]["arm"],
                    }
                else:
                    result = compute(
                        path,
                        a.dataset / batch / body / sid / (sid + "_sim.ply"),
                        folder,
                        a,
                    )
                record_json(file, {**result, "protocol": proto})
            rec = json.loads(file.read_text())
            if rec["protocol"] != proto:
                raise ValueError("Different saved correction")
            cache.setdefault(sig, rec)
            item = {
                "failure": rec.get("failure"),
                "source_failure": original["failure"],
            }
            if not rec.get("failure"):
                for key in ("static", "self_collisions", "body_collisions"):
                    item[key] = rec["drape"][key]
                item["surface_error_to_dataset_mm"] = (
                    sum(
                        rec["distance"][k]["mean_mm"]
                        for k in ("candidate_to_reference", "reference_to_candidate")
                    )
                    / 2
                )
                if not clean.get("failure"):
                    edges = [tuple(e) for e in pf[arm]["target"]]
                    item["chord_rms_vs_pristine"] = [
                        distance(x, y)
                        for x, y in zip(
                            material(rec, cfg, edges), material(clean, cfg, edges)
                        )
                    ]
            summary[gid + "_" + arm] = item
    record_json(a.out / "summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "preflight",
        "correction",
        "config",
        "baseline",
        "dataset",
        "system-dir",
        "texture",
        "out",
    ):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--idle-card", action="store_true")
    run(p.parse_args())
