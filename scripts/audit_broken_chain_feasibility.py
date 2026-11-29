"""Locate program-passing drafts inside the repair budget using the clean twin as an oracle."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from evaluate_contextual_seam_lengths import selected_rows
from measure_secondary_gather_edit import decode
from prepare_recovered_drapes import record_json
from trace_sparse_repairs import seam_checks

from sewable.check import check_pattern
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges
from sewable.solver.variables import VarIndex


def assessment(pattern, graph, targets, initially_valid):
    report = check_pattern(pattern, graph).to_json()
    checks = seam_checks(report["items"])
    valid = {k for k, v in checks.items() if v["status"] in ("pass", "warn")}
    return {
        "targets_pass": all(k in valid for k in targets),
        "lost_valid_seams": len(initially_valid - valid),
        "whole_program_pass": all(
            report["summary"][k]["status"] in ("pass", "warn")
            for k in ("T0", "T1", "T2")
        ),
    }


def audit(case, clean, damaged):
    truth = clean["messages"][-1]["content"][0]["text"]
    if clean["messages"][-1] != damaged["messages"][-1] or clean["meta"].get(
        "vocab"
    ) != damaged["meta"].get("vocab"):
        raise ValueError("Reference program or geometry encoding changed")
    ref, graph = decode(truth, clean["geometry_text"])
    raw, _ = decode(truth, damaged["geometry_text"])
    targets = (pair(case["long"], case["short"]), pair(*case["equal"]))
    checks = seam_checks(check_pattern(raw, graph).to_json()["items"])
    if any(checks[k]["status"] != "fail" for k in targets):
        raise ValueError("Input does not fail on both selected targets")
    initially_valid = {k for k, v in checks.items() if v["status"] in ("pass", "warn")}
    out = {
        "id": case["id"],
        "clean": assessment(ref, graph, targets, initially_valid),
        "witnesses": [],
    }
    if set(raw.panels) != set(ref.panels) or any(
        p.endpoints != ref.panels[n].endpoints
        or [e.kind for e in p.edges] != [e.kind for e in ref.panels[n].edges]
        for n, p in raw.panels.items()
    ):
        out["incompatible_outline"] = True
        return out
    ix = VarIndex(raw, eliminate_mirror=False)
    x = ix.read_full(raw)
    delta = ix.read_full(ref) - x
    lengths = np.linalg.norm(delta, axis=1, keepdims=True)
    maximum = float(lengths.max())
    out["clean_slot_displacement_mm"] = maximum
    # Native arc radii stay as observed. The checker sees the actual resulting outline.
    for rule, step in (
        ("uniform", delta * min(1, 5 / max(maximum, 1e-12))),
        ("per_point", delta * np.minimum(1, 5 / np.maximum(lengths, 1e-12))),
    ):
        for fraction in (0.25, 0.5, 0.75, 1):
            q = raw.copy()
            ix.write_full(q, x + fraction * step)
            move = float(np.linalg.norm(ix.read_full(q) - x, axis=1).max())
            if move > 5.000001:
                raise ValueError("Oracle construction exceeded the motion budget")
            if _degenerate_edges(q, SolverConfig().min_edge_mm, raw):
                continue
            grade = assessment(q, graph, targets, initially_valid)
            out["witnesses"].append(
                {"rule": rule, "fraction": fraction, "max_move_mm": move, **grade}
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("clean", "damaged", "selected", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    cases = json.loads(a.selected.read_text())
    ids = {r["id"] for r in cases}
    c, d = (selected_rows(path, None, ids) for path in (a.clean, a.damaged))
    record_json(a.out, [audit(case, c[case["id"]], d[case["id"]]) for case in cases])
