"""Change only the relations on input stitch pairs; grade repairs against the full reference graph.

Run each arm on the same frozen input view. Other declared constraints, including
auxiliary relations outside its stitch list, are held fixed. Do not use this oracle-
assisted comparison as an end-to-end score.
"""
import argparse
from collections import defaultdict
from itertools import islice
import json
import math
from pathlib import Path

from sewable.check import check_pattern
from sewable.gen.schema import schema_violations, text_to_pattern
from sewable.solver import SolverConfig, accepted, solve

SEAMS = {"seam_equal", "ease", "gather"}


def pair(a, b):
    return tuple(sorted((tuple(a), tuple(b))))


def length_relation(a, b, la, lb):
    if la < lb:
        a, b, la, lb = b, a, lb, la
    ratio = la / max(lb, 1e-6)
    if la - lb <= 1.0:
        return ["seam_equal", a, b]
    if ratio <= 1.10:
        return ["ease", a, b, round(min(ratio - 1, 0.5), 3)]
    return ["gather", a, b, round(ratio, 3)]


def substituted_target(target, stitches, prediction, observed_gather_ratio=False):
    visible = {pair(a,b) for a,b,*_ in stitches}
    if len(visible) != len(stitches):
        raise ValueError("Repeated visible stitch")
    guesses = defaultdict(list)
    if prediction is None:
        for a, b, _, la, lb in stitches:
            guesses[pair(a, b)].append(length_relation(a, b, la, lb))
    else:
        lengths = {(tuple(a), tuple(b)): (la, lb) for a,b,_,la,lb in stitches}
        for row in json.loads(prediction)["constraints"]:
            if row[0] in SEAMS:
                if observed_gather_ratio and row[0] == "gather":
                    a, b = tuple(row[1]), tuple(row[2])
                    if (a, b) in lengths:
                        la, lb = lengths[a, b]
                    elif (b, a) in lengths:
                        lb, la = lengths[b, a]
                    else:
                        continue
                    if lb > 0 and math.isfinite(la/lb) and la/lb >= 1.10:
                        row = [*row[:3], round(la/lb, 3)]
                guesses[pair(row[1], row[2])].append(row)
    changed = []
    used = set()
    for row in target["constraints"]:
        if row[0] in SEAMS and (key := pair(row[1], row[2])) in visible:
            if key in used or len(guesses[key]) != 1:
                raise ValueError("Missing or non-unique relation on a visible stitch")
            changed.append(guesses[key][0])
            used.add(key)
        else:
            changed.append(row)
    if used != visible:
        raise ValueError("Visible stitch without a reference declaration")
    return dict(target, constraints=changed)


def evaluate(rec, prediction, config, observed_gather_ratio=False, predicted_context=None):
    geometry = rec["geometry_text"]
    target = rec["messages"][-1]["content"][0]["text"]
    p, oracle, errors = text_to_pattern(target, geometry_text=geometry)
    if schema_violations(errors):
        raise ValueError(f"Reference decode: {errors}")
    stitches = json.loads(geometry)["stitches"]
    if predicted_context:
        proposal = json.loads(prediction)
        if predicted_context == "model":
            new_target = proposal
        else:
            rules = {pair(a, b): (["seam_equal", a, b] if predicted_context == "equal"
                                  else length_relation(a, b, la, lb)) for a, b, _, la, lb in stitches}
            if len(rules) != len(stitches):
                raise ValueError("Repeated input stitch")
            rows = []
            covered = set()
            for row in proposal["constraints"]:
                if row[0] in SEAMS and (key := pair(*row[1:3])) in rules:
                    if key not in covered:
                        rows.append(rules[key])
                        covered.add(key)
                else:
                    rows.append(row)
            rows.extend(rule for key, rule in rules.items() if key not in covered)
            new_target = dict(proposal, constraints=rows)
    else:
        new_target = substituted_target(json.loads(target), stitches, prediction, observed_gather_ratio)
    predicted_pattern, graph, errors = text_to_pattern(json.dumps(new_target), geometry_text=geometry)
    if schema_violations(errors):
        raise ValueError(f"Substituted graph: {errors}")
    if predicted_context:
        # Compact inputs can reconstruct panels from predicted mirror declarations.
        # Require the independent checker to cover all reference panels and stitches.
        expected = {k: len(panel.edges) for k, panel in p.panels.items()}
        actual = {k: len(panel.edges) for k, panel in predicted_pattern.panels.items()}
        if expected != actual or [(s.a, s.b) for s in p.stitches] != [(s.a, s.b) for s in predicted_pattern.stitches]:
            raise ValueError("Predicted assembly does not cover the reference topology")
        p = predicted_pattern
    result = solve(p, graph, config)
    report = check_pattern(result.pattern, oracle).to_json()
    levels = {k: report["summary"][k] for k in ("T0","T1","T2")}
    checks = [{"ids": item["ids"], "check": item["check"], "status": item["status"],
               "value": item["value"], "unit": item["unit"]}
              for item in report["items"] if item["check"] in ("seam_length", "ease_ratio", "gather_ratio")]
    return {"solver": result.summary(), "accepted": bool(accepted(result)), "after": levels,
            "joint": bool(accepted(result)) and all(v["status"] in ("pass","warn") for v in levels.values()),
            "seam_checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--predictions", type=Path, help="Raw model JSONL. Omit for the D-037 length rule.")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--observed-gather-ratio", action="store_true",
                        help="For a predicted gather with compatible directed lengths, use the shown ratio")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--predicted-context", choices=("model", "length", "equal"),
                        help="Decode the full prediction including non-seam constraints and quantities. "
                             "Optionally replace its visible seam rows with length rules or equality.")
    args = parser.parse_args()
    if args.observed_gather_ratio and not args.predictions:
        parser.error("--observed-gather-ratio requires model predictions")
    if args.predicted_context and (not args.predictions or args.observed_gather_ratio):
        parser.error("--predicted-context requires unmodified model predictions")
    predictions = {}
    if args.predictions:
        with args.predictions.open() as stream:
            for row in map(json.loads, stream):
                if row["id"] in predictions:
                    raise ValueError("Repeated prediction ID")
                predictions[row["id"]] = row["text"]
    config = SolverConfig(max_move_mm=5.0, move_budget="fail")
    with args.records.open() as stream, args.out.open("x", buffering=1) as out:
        records = list(map(json.loads, islice(stream, args.limit)))
        ids = {r["id"] for r in records}
        if len(ids) != args.limit or (args.predictions and not ids <= predictions.keys()):
            raise ValueError("Incomplete inputs")
        for rec in records:
            row = {"id": rec["id"]}
            try:
                row.update(evaluate(rec, predictions.get(rec["id"]), config, args.observed_gather_ratio,
                                    args.predicted_context))
            except (KeyError, TypeError, IndexError, ValueError, ArithmeticError, RuntimeError) as exc:
                row["evaluation_failure"] = f"{type(exc).__name__}: {exc}"
                row["joint"] = False
            print(json.dumps(row), file=out)


if __name__ == "__main__":
    main()
