"""Measure how an edit to the short side of a gather propagates through each inferred graph."""

import argparse
import json
from itertools import islice
from pathlib import Path

from compare_visible_repairs import (
    full_prediction,
    pair,
    require_topology,
    substituted_target,
)

from sewable.check import check_pattern
from sewable.gen.schema import schema_violations, text_to_pattern
from sewable.solver import SolverConfig, accepted
from sewable.solver.accept import displacement_stats
from sewable.solver.edit import apply_edit


def measure_edit(arm_pattern, g, oracle, short, long, ratio, base, original=None, trial=None, edited=None):
    if trial is None:
        trial = {}
    quantity = "experiment_short_gather_edge"
    if quantity in g.quantities:
        raise ValueError("Requested edit quantity collides with a source name")
    for delta in (0, 5):
        edit = {
            "kind": "dimension",
            "quantity": quantity,
            "value": base + delta,
            "soft": False,
            "define": {"kind": "edge_length", "refs": [short]},
        }
        r = apply_edit(arm_pattern, g, edit, SolverConfig(max_move_mm=5.0, move_budget="fail"))
        a = r.pattern.edge(tuple(long)).length()
        b = r.pattern.edge(tuple(short)).length()
        grades = check_pattern(r.pattern, oracle).to_json()["summary"]
        levels = {k: grades[k]["status"] for k in ("T0", "T1", "T2")}
        joint = (
            accepted(r)
            and abs(b - base - delta) <= 0.1
            and all(x in ("pass", "warn") for x in levels.values())
        )
        trial[str(delta)] = {
            "accepted": bool(accepted(r)),
            "reason": r.reason,
            "joint": bool(joint),
            "independent_levels": levels,
            "short_mm": b,
            "long_mm": a,
            "program_residual_mm": abs(a / ratio - b),
            "budget_mm": r.diagnostics["edit"]["budget_mm"],
        }
        if original is not None:
            trial[str(delta)]["total_max_move_mm"] = displacement_stats(r, original=original)["max_mm"]
        if edited is not None and accepted(r):
            edited[delta] = r.pattern
    trial["propagation_error_mm"] = abs((trial["5"]["long_mm"] - trial["0"]["long_mm"]) / ratio - 5)
    trial["propagated"] = bool(
        trial["0"]["joint"] and trial["5"]["joint"] and trial["propagation_error_mm"] <= 1.0
    )
    return trial


def run_case(record, arms, full_rules=None):
    geom = record["geometry_text"]
    target = record["messages"][-1]["content"][0]["text"]
    stitches = json.loads(geom)["stitches"]
    visible = {pair(a, b) for a, b, *_ in stitches}
    source = json.loads(target)
    gathers = sorted(
        (row for row in source["constraints"] if row[0] == "gather" and pair(*row[1:3]) in visible),
        key=lambda row: pair(*row[1:3]),
    )
    if not gathers:
        return None
    _, long, short, ratio = gathers[0]
    p, oracle, issues = text_to_pattern(target, geometry_text=geom)
    if schema_violations(issues):
        raise ValueError(issues)
    base = p.edge(tuple(short)).length()
    record_out = {
        "id": record["id"],
        "long": long,
        "short": short,
        "factor": ratio,
        "input_short_mm": base,
        "arms": {},
    }
    for arm, predictions in arms.items():
        trial = {}
        record_out["arms"][arm] = trial
        try:
            arm_pattern = p
            if predictions is None:
                g = oracle
            else:
                use_full = full_rules and arm in full_rules
                raw = predictions[record["id"]]
                clone = (
                    full_prediction(raw, stitches, full_rules[arm])
                    if use_full
                    else substituted_target(source, stitches, raw)
                )
                decoded, g, issues = text_to_pattern(json.dumps(clone), geometry_text=geom)
                if schema_violations(issues):
                    raise ValueError(issues)
                if use_full:
                    require_topology(p, decoded)
                    arm_pattern = decoded
            measure_edit(arm_pattern, g, oracle, short, long, ratio, base, trial=trial)
        except (KeyError, ValueError, TypeError, IndexError, ArithmeticError, RuntimeError) as e:
            trial.update(failure=str(e), propagated=False)
    return record_out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--arm", action="append", default=[], metavar="NAME=RAW")
    ap.add_argument(
        "--full-predictions",
        type=Path,
        help="Compare model, D-037 and equality in the same predicted context",
    )
    ap.add_argument(
        "--limit", type=int, default=20, help="Take the first eligible garments within 500 validation rows"
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    arms = {"oracle": None}
    full_rules = {}
    if args.full_predictions:
        with args.full_predictions.open() as f:
            rows = list(map(json.loads, f))
        index = {r["id"]: r["text"] for r in rows}
        if len(rows) != len(index):
            raise ValueError("Duplicate full prediction ID")
        for rule in ("model", "length", "equal"):
            name = "full_" + rule
            arms[name] = index
            full_rules[name] = rule
    for setting in args.arm:
        name, file = setting.split("=", 1)
        if name in arms:
            raise ValueError("Repeated arm name")
        with Path(file).open() as f:
            rows = list(map(json.loads, f))
        arms[name] = {r["id"]: r["text"] for r in rows}
        if len(rows) != len(arms[name]):
            raise ValueError("Repeated prediction ID")
    count = 0
    with args.records.open() as stream, args.out.open("x", buffering=1) as out:
        for r in map(json.loads, islice(stream, 500)):
            result = run_case(r, arms, full_rules)
            if result is not None:
                print(json.dumps(result), file=out)
                count += 1
            if count == args.limit:
                break
    if count != args.limit:
        raise ValueError("Insufficient eligible records")


if __name__ == "__main__":
    main()
