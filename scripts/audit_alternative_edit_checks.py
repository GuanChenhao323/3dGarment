"""Identify the original program checks that each native or reconstructed alternative fails."""

import argparse
import json
from pathlib import Path

import numpy as np
from prepare_recovered_drapes import record_json
from trace_sparse_repairs import by_id

from sewable.check import check_pattern
from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import schema_violations, text_to_pattern
from sewable.gen.train import target_of


def in_encoded_order(template, path):
    native = load_garmentcode(path)
    out = template.copy()
    if set(out.panels) != set(native.panels):
        raise ValueError("Different panel roster")
    for name, panel in out.panels.items():
        edges = native.panels[name].edges
        xy = {}
        for (a, b), edge in zip(panel.endpoints, edges, strict=True):
            for i, pos in ((a, edge.pts[0]), (b, edge.pts[-1])):
                if i in xy and not np.allclose(xy[i], pos, atol=1e-7, rtol=0):
                    raise ValueError("Inconsistent vertex correspondence")
                xy[i] = pos
        panel.vertices = np.stack([xy[i] for i in range(len(panel.vertices))])
        panel.edges = edges
        panel.sync_edges()
    return out


def failures(pattern, graph):
    return [
        row
        for row in check_pattern(pattern, graph).to_json()["items"]
        if row["level"] in ("T0", "T1", "T2")
        and row["status"] not in ("pass", "warn", "skip")
    ]


def run(a):
    clean, sparse = (by_id(p, 500) for p in (a.clean, a.sparse))
    results = {}
    for case in json.loads((a.study / "selection.json").read_text()):
        gid = case["id"]
        sid = gid.split("__")[-1]
        records = [v[gid + ":geo2con"] for v in (clean, sparse)]
        if target_of(records[0]) != target_of(records[1]):
            raise ValueError("Reference changes across input views")
        baseline = {}
        for name, rec in zip(("clean", "sparse"), records):
            raw, graph, issues = text_to_pattern(
                target_of(rec), geometry_text=rec["geometry_text"]
            )
            if schema_violations(issues):
                raise ValueError("Invalid reference")
            baseline[name] = failures(raw, graph)
        spec = sid + "_specification.json"
        for arm in ("A", "B"):
            native = in_encoded_order(raw, a.study / sid / arm / spec)
            baseline["native_" + arm] = failures(native, graph)
        policy = a.fields / sid / a.policy
        scores = json.loads((policy / "results.json").read_text())
        for method in ("attributed", "length"):
            for arm, control in zip(("A", "B"), scores["controls"], strict=True):
                name = method + "_" + arm
                pattern = in_encoded_order(raw, policy / name / spec)
                items = failures(pattern, graph)
                passed = scores["trials"][control][method]["two"]["trials"][-1][
                    "checks"
                ]
                if bool(items) == passed:
                    raise ValueError(
                        "Rechecked status differs from the in-memory solver trial"
                    )
                baseline[name] = items
        results[sid] = baseline
    record_json(a.out, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("clean", "sparse", "study", "fields", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--policy", default="transfer_ease")
    run(p.parse_args())
