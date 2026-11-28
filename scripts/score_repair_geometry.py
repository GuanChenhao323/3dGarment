"""Compare deployed repair and the input with the paired clean pattern in its own panel frame."""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
from compare_visible_repairs import full_prediction, require_topology
from trace_sparse_repairs import by_id

from sewable.check import check_pattern
from sewable.core.pattern import Pattern
from sewable.gen.schema import schema_violations, text_to_pattern
from sewable.solver import SolverConfig, accepted, solve


def samples(pattern):
    # Each edge contributes four fixed parameter values, including its start.
    return np.array(
        [
            edge.point(t)
            for name in sorted(pattern.panels)
            for edge in pattern.panels[name].edges
            for t in (0.0, 0.25, 0.5, 0.75)
        ]
    )


def score(pattern, clean, raw, oracle):
    require_topology(clean, pattern)
    for name, panel in clean.panels.items():
        if list(map(tuple, panel.endpoints)) != list(map(tuple, pattern.panels[name].endpoints)):
            raise ValueError("Edge endpoint order differs")
    view, ref = samples(pattern), samples(clean)
    error = np.linalg.norm(view - ref, axis=1)
    dirty = np.linalg.norm(raw - ref, axis=1) > 1e-6
    grades = check_pattern(pattern, oracle).to_json()["summary"]
    return {
        "mae_mm": float(error.mean()),
        "rms_mm": float(np.sqrt(np.mean(error**2))),
        "p95_mm": float(np.percentile(error, 95)),
        "points": len(error),
        "changed_input_points": int(dirty.sum()),
        "changed_error_sum_mm": float(error[dirty].sum()),
        "unchanged_error_sum_mm": float(error[~dirty].sum()),
        "unchanged_now_over_1mm": int(np.sum(error[~dirty] > 1)),
        "checks_pass": all(grades[k]["status"] in ("pass", "warn") for k in ("T0", "T1", "T2")),
    }


def evaluate(record, clean_record, prediction, rule, retry, directory):
    gid = record["id"]
    if record["messages"][-1] != clean_record["messages"][-1]:
        raise ValueError("Different reference declarations on paired views")
    target = record["messages"][-1]["content"][0]["text"]
    geom = record["geometry_text"]
    raw, oracle, ir = text_to_pattern(target, geometry_text=geom)
    clean, _, ic = text_to_pattern(target, geometry_text=clean_record["geometry_text"])
    if schema_violations(ir + ic):
        raise ValueError("Invalid reference decode")
    raw_points = samples(raw)
    baseline = score(raw, clean, raw_points, oracle)
    out = {"id": gid, "raw": baseline, "standard": baseline, "bounded": baseline, "solver_accepted": False}
    try:
        graph = full_prediction(prediction, json.loads(geom)["stitches"], rule)
        initial, inferred, issues = text_to_pattern(json.dumps(graph), geometry_text=geom)
        if schema_violations(issues):
            raise ValueError(str(issues))
        require_topology(raw, initial)
        result = solve(initial, inferred, SolverConfig(move_budget="fail", max_move_mm=5.0))
    except (KeyError, ValueError, TypeError, IndexError, ArithmeticError, RuntimeError) as exc:
        out["decode_or_solver_failure"] = str(exc)
        return out
    out["reason"] = result.reason
    if accepted(result):
        out["solver_accepted"] = True
        out["standard"] = out["bounded"] = score(result.pattern, clean, raw_points, oracle)
    elif retry and retry.get("selected") in ("clipped", "optimized"):
        if result.reason != "moved_too_much":
            raise ValueError("Archived recovery for incompatible original rejection")
        out["budget_recovered"] = True
        repaired = Pattern.from_json(json.loads((directory / retry["pattern"]).read_text()))
        out["bounded"] = score(repaired, clean, raw_points, oracle)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("records", "clean", "predictions", "out"):
        ap.add_argument("--" + key, type=Path, required=True)
    ap.add_argument("--budget", type=Path)
    ap.add_argument("--rule", choices=("model", "length", "equal"), required=True)
    ap.add_argument("--limit", type=int, default=500)
    args = ap.parse_args()
    with args.records.open() as f, args.clean.open() as g:
        inputs = list(map(json.loads, islice(f, args.limit)))
        matched = list(map(json.loads, islice(g, args.limit)))
    ids = [r["id"] for r in inputs]
    if len(set(ids)) != args.limit or ids != [r["id"] for r in matched]:
        raise ValueError("Incomplete paired inputs")
    preds = by_id(args.predictions)
    recovery = by_id(args.budget) if args.budget else {}
    directory = args.budget.parent / args.rule if args.budget else None
    with args.out.open("x", buffering=1) as f:
        for r, clean in zip(inputs, matched, strict=True):
            gid = r["id"]
            row = evaluate(r, clean, preds[gid]["text"], args.rule, recovery.get(gid), directory)
            print(json.dumps(row), file=f)


if __name__ == "__main__":
    main()
