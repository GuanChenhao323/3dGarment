"""Compare two requested outputs with the best possible radius of a single shared prediction."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import yaml
from prepare_recovered_drapes import record_json
from trace_alternative_material_edges import ARMS, distance, extract, probe_edges

from sewable.core.pattern import load_garmentcode


def bound(a_refs, b_refs, first, second):
    pairs = list(product(a_refs, b_refs))
    separation = min(distance(a, b) for a, b in pairs)
    worst = max(max(distance(first, a), distance(second, b)) for a, b in pairs)
    response = max(distance(second - first, b - a) for a, b in pairs)
    return {
        "single_prediction_lower_bound": separation / 2,
        "worst_target_error": worst,
        "worst_contrast_error": response,
        "beats_single_absolute": worst + 1e-8 < separation / 2,
        "beats_zero_contrast": response + 1e-8 < separation,
    }


def planar(study, fields, row, fixed, policy):
    gid = row["id"]
    sid = gid.split("__")[-1]
    case = study / sid
    spec = sid + "_specification.json"
    target = json.loads((fixed / row["cohort"] / (sid + ".json")).read_text())
    edits = json.loads((case / "edits.json").read_text())
    if target["id"] != gid or edits["id"] != gid:
        raise ValueError("Different edit reference")
    query = tuple(edits["selected_edge"])
    requested = {tuple(target["request"][k]) for k in ("short", "long")} | {query}
    patterns = {k: load_garmentcode(case / k / spec) for k in ("A", "B", "single")}
    candidates = fields / sid / policy if fields else case
    for m in ("attributed", "length"):
        for label in "AB":
            arm = m + "_" + label
            patterns[arm] = load_garmentcode(candidates / arm / spec)

    def order(p):
        return [
            (name, i)
            for name in sorted(p.panels)
            for i in range(len(p.panels[name].edges))
        ]

    keys = order(patterns["A"])
    if any(order(p) != keys for p in patterns.values()):
        raise ValueError("Different edge topology")
    regions = {
        "measured": [query],
        "unrequested": [e for e in keys if e not in requested],
        "other_panels": [e for e in keys if e[0] not in {k[0] for k in requested}],
    }
    output = {}
    for label, edges in regions.items():
        if not edges:
            continue
        values = {
            k: np.array([p.edge(e).length() for e in edges])
            for k, p in patterns.items()
        }
        output[label] = {"edges": len(edges), "methods": assess(values, ("A",), ("B",))}
    return output


def assess(values, a_keys, b_keys):
    output = {}
    for method in ("single", "attributed", "length"):
        first, second = (
            (method, method) if method == "single" else (method + "_A", method + "_B")
        )
        if first in values and second in values:
            output[method] = bound(
                [values[k] for k in a_keys],
                [values[k] for k in b_keys],
                values[first],
                values[second],
            )
    return output


def draped(study, source, row, config, donor_fields, fixed):
    gid = row["id"]
    sid = gid.split("__")[-1]
    keys = probe_edges(source, row, donor_fields, fixed)
    cache, values, paths = {}, {}, set()
    for arm in ARMS:
        entry = json.loads(
            (study / sid / "simulations" / arm / "result.json").read_text()
        )
        if (entry["protocol"]["id"], entry["protocol"]["arm"]) != (gid, arm):
            raise ValueError("Different native drape")
        if entry.get("failure"):
            continue
        if arm in ARMS[:4]:
            path = Path(entry["drape"]["final_mesh"]).resolve()
            if path in paths:
                raise ValueError("Duplicate native reference state")
            paths.add(path)
        values[arm] = extract(entry, config, set(keys.values()), cache, False)
    if len(paths) < 4:
        return {"missing_reference": True}
    return {
        region: {
            metric: assess(
                {arm: v[e][0][metric] for arm, v in values.items()},
                ("A1", "A2"),
                ("B1", "B2"),
            )
            for metric in values["A1"][e][0]
        }
        for region, e in keys.items()
    }


if __name__ == "__main__":
    import hashlib

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "fixed", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("fields", "drapes", "config", "donor-fields"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--policy", default="transfer_ease")
    a = p.parse_args()
    if bool(a.drapes) != bool(a.config):
        p.error("A drape study and its configuration must be supplied together")
    rows = json.loads((a.source / "selection.json").read_text())
    if a.drapes:
        if json.loads((a.drapes / "selection.json").read_text()) != rows:
            raise ValueError("Different 2D and 3D cohort")
        config = (
            hashlib.sha256(a.config.read_bytes()).hexdigest(),
            yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"],
        )
    a.out.mkdir(exist_ok=True, parents=True)
    for row in rows:
        result = {
            "id": row["id"],
            "lengths": planar(a.source, a.fields, row, a.fixed, a.policy),
        }
        if a.drapes:
            result["drape"] = draped(
                a.drapes, a.source, row, config, a.donor_fields, a.fixed
            )
        record_json(a.out / (row["id"].split("__")[-1] + ".json"), result)
        print(row["id"], flush=True)
