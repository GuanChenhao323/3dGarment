"""Replay source programs for v2 clean gathers that contradict the ordinary length threshold."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from ablation_grade import RATIO_EASE_MAX
from assets.bodies.body_params import BodyParameters
from prepare_recovered_drapes import record_json
from replay_fixed_fullness_edits import (
    DRAFT_ERRORS,
    declared,
    distances,
    samples,
    topology,
)

from sewable.core.pattern import load_garmentcode
from sewable.harvest.reinstantiate import harvest_design


def run(a):
    grouped = defaultdict(list)
    for row in json.loads(a.traces.read_text())["seams"]:
        if row["truth"] == "gather":
            grouped[row["id"].split(":")[0]].append(row)
    a.out.mkdir(parents=True, exist_ok=True)
    harvested = {}
    with a.rules.open() as stream:
        for item in map(json.loads, stream):
            gid = item["id"]
            if gid not in grouped:
                continue
            for c in item["constraints"]["constraints"]:
                if c["type"] == "gather":
                    key = (gid, tuple(c["args"]["a"]), tuple(c["args"]["b"]))
                    harvested.setdefault(key, []).append(c)
    rows = []
    for gid, seams in grouped.items():
        batch, body, sid = gid.split("__")
        folder = a.dataset / batch / body / sid
        released = load_garmentcode(folder / (sid + "_specification.json"))
        degree = Counter(k for s in released.stitches for k in (s.a, s.b))
        pairings = Counter(frozenset((s.a, s.b)) for s in released.stitches)
        copy_ok = False
        meta = {}
        try:
            design = yaml.safe_load(
                (folder / (sid + "_design_params.yaml")).read_text()
            )["design"]
            src, g = harvest_design(
                design,
                BodyParameters(str(folder / (sid + "_body_measurements.yaml"))),
                name=sid,
                fill_uncovered=False,
            )
            copy_ok = topology(src) == topology(released)
            if copy_ok:
                meta["replay_outline_max_mm"] = distances(
                    samples(src), samples(released)
                )["max_mm"]
        except DRAFT_ERRORS as err:
            meta["replay_failure"] = str(err)
        for row in seams:
            long, short = tuple(row["a"]), tuple(row["b"])
            if not pairings[frozenset((long, short))]:
                raise ValueError("Frozen pair absent from original CAD")
            lengths = [released.edge(k).length() for k in (long, short)]
            ratio = max(lengths) / min(lengths)
            factor = row["gold_parameters"]["r"]
            matches = harvested.get((gid, long, short), [])
            if len(matches) != 1 or abs(matches[0]["args"]["r"] - factor) > 0.00051:
                raise ValueError("Frozen declaration and original harvest differ")
            annotation = matches[0]["meta"]
            raw = declared(g, short, long) if copy_ok else None
            result = {
                "id": gid,
                "long": list(long),
                "short": list(short),
                "released_lengths_mm": lengths,
                "encoded_ratio": row["observed_ratio"],
                "released_ratio": ratio,
                "released_below_threshold": ratio <= RATIO_EASE_MAX,
                "frozen_factor": factor,
                "released_residual_mm": abs(lengths[0] / factor - lengths[1]),
                "edge_stitch_degrees": [degree[long], degree[short]],
                "replay_topology_matches": copy_ok,
                "replayed_declared_factor": raw,
                "replays_frozen_factor": raw is not None
                and abs(raw - factor) <= 0.00051,
                "model_type": row["predicted"],
                "program_mismatch_unexplained": bool(
                    annotation.get("program_mismatch_unexplained")
                ),
                "uncertain_cause": annotation.get("uncertain_cause"),
                "program_mismatch_mm": annotation.get("program_mismatch_mm"),
                "rule_seq": annotation.get("rule_seq"),
                "full_match": row["full_match"],
                **meta,
            }
            rows.append(result)
        print(sid, len(seams), copy_ok, flush=True)
    fields = {
        "seams": len(rows),
        "garments": len(grouped),
        "remain_below_threshold": sum(r["released_below_threshold"] for r in rows),
        "all_edges_unique": sum(r["edge_stitch_degrees"] == [1, 1] for r in rows),
        "same_topology": sum(r["replay_topology_matches"] for r in rows),
        "exact_geometry_and_declaration": sum(
            r.get("replay_outline_max_mm", float("inf")) <= 1e-4
            and r["replays_frozen_factor"]
            for r in rows
        ),
        "source_residual_over_3mm": sum(r["released_residual_mm"] > 3 for r in rows),
    }
    record_json(a.out / "results.json", {"summary": fields, "seams": rows})
    print(fields, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("traces", "dataset", "rules", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
