"""Apply matched absolute edits to the actual deployed raw, standard and recovered geometries."""

import argparse
import json
from itertools import islice
from pathlib import Path

from compare_visible_repairs import full_prediction, pair, require_topology
from probe_budget_feasibility import probe
from trace_gather_edits import measure_edit
from trace_sparse_repairs import by_id

from sewable.check import check_pattern
from sewable.gen.schema import schema_violations, text_to_pattern
from sewable.solver import SolverConfig, accepted, solve


def precision_copy(pattern):
    data = pattern.to_json()
    for name, panel in pattern.panels.items():
        desc = data["panels"][name]
        desc["vertices"] = panel.vertices.tolist()
        for edge, row in zip(panel.edges, desc["edges"], strict=True):
            if "ctrl" in row:
                row["ctrl"] = [v.tolist() for v in edge.pts[1:-1]]
    return data


def evaluate(record, prediction, original, retry, args):
    gid = record["id"]
    target = record["messages"][-1]["content"][0]["text"]
    geometry = record["geometry_text"]
    stitches = json.loads(geometry)["stitches"]
    visible = {pair(*s[:2]) for s in stitches}
    gathers = [c for c in json.loads(target)["constraints"] if c[0] == "gather" and pair(*c[1:3]) in visible]
    if not gathers:
        return None
    _, long, short, ratio = min(gathers, key=lambda c: pair(*c[1:3]))
    ref, oracle, issues = text_to_pattern(target, geometry_text=geometry)
    if schema_violations(issues):
        raise ValueError(f"Invalid reference: {issues}")
    base = ref.edge(tuple(short)).length()
    out = {"id": gid, "short": short, "long": long, "ratio": ratio, "input_short_mm": base, "stages": {}}
    proposal = full_prediction(prediction, stitches, args.rule)
    p, graph, issues = text_to_pattern(json.dumps(proposal), geometry_text=geometry)
    if schema_violations(issues):
        if "evaluation_failure" not in original:
            raise ValueError("Unexpected prediction decode failure")
        out["failure"] = str(issues)
        return out
    require_topology(ref, p)
    standard = solve(p, graph, SolverConfig(max_move_mm=5.0, move_budget="fail"))
    if accepted(standard) != original["accepted"] or standard.reason != original["solver"]["reason"]:
        raise ValueError("Original solve did not reproduce")
    patterns = {"raw": p}
    standard_key = "raw"
    if accepted(standard):
        standard_key = "standard"
        patterns[standard_key] = standard.pattern
    bounded_key = standard_key
    if retry and retry.get("selected") in ("clipped", "optimized"):
        rerun, bounded = probe(record, prediction, 5.0, args.rule)
        if rerun["selected"] != retry["selected"] or bounded is None:
            raise ValueError("Budget recovery did not reproduce")
        archived = json.loads((args.budget.parent / args.rule / retry["pattern"]).read_text())
        if json.loads(json.dumps(bounded.to_json())) != archived:
            raise ValueError("Recovered pattern differs from saved solver result")
        bounded_key = "bounded"
        patterns[bounded_key] = bounded
        if args.save_patterns:
            path = args.save_patterns / retry["pattern"]
            with path.open("x") as f:
                json.dump(precision_copy(bounded), f)
            out["full_precision_pattern"] = path.name
    for name, start in patterns.items():
        grades = check_pattern(start, oracle).to_json()["summary"]
        good = all(grades[k]["status"] in ("pass", "warn") for k in ("T0", "T1", "T2"))
        trial = {}
        try:
            measure_edit(start, graph, oracle, short, long, ratio, base, original=p, trial=trial)
        except (ValueError, KeyError, TypeError, IndexError, RuntimeError, ArithmeticError) as exc:
            trial.update(failure=str(exc), propagated=False)
        out["stages"][name] = {"checks_before_edit": good, "edit": trial}
    out.update(standard=standard_key, bounded=bounded_key)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("records", "predictions", "repairs", "budget", "out"):
        ap.add_argument("--" + key, type=Path, required=True)
    ap.add_argument("--rule", choices=("model", "length", "equal"), required=True)
    ap.add_argument("--save-patterns", type=Path)
    ap.add_argument("--limit", type=int, default=324)
    args = ap.parse_args()
    if args.save_patterns:
        args.save_patterns.mkdir(parents=True, exist_ok=True)
    preds, repairs, recoveries = (by_id(p) for p in (args.predictions, args.repairs, args.budget))
    with args.records.open() as f:
        records = list(map(json.loads, islice(f, 500)))
    ids = [r["id"] for r in records]
    rejected = [gid for gid in ids if repairs[gid].get("solver", {}).get("reason") == "moved_too_much"]
    if (
        len(set(ids)) != 500
        or set(preds) != set(ids)
        or list(repairs) != ids
        or list(recoveries) != rejected
    ):
        raise ValueError("Incomplete input, original or budget-recovery arm")
    n = 0
    with args.out.open("x", buffering=1) as f:
        for record in records:
            gid = record["id"]
            row = evaluate(record, preds[gid]["text"], repairs[gid], recoveries.get(gid), args)
            if row is not None:
                print(json.dumps(row), file=f)
                n += 1
            if n == args.limit:
                break
    if n != args.limit:
        raise ValueError("Incomplete edit cohort")


if __name__ == "__main__":
    main()
