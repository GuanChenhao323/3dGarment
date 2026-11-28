"""Locate the frozen grader's ratio-disagreement matches and misses on individual seams."""

import argparse
import json
from collections import Counter
from pathlib import Path

from ablation_grade import RATIO_EASE_MAX, SEAM, TYPES, _edge_key
from prepare_recovered_drapes import record_json

from sewable.core.constraints import ConstraintGraph
from sewable.core.pattern import Pattern
from sewable.gen.metrics import constraint_pr


def run(arm, out, track=None):
    grade = json.loads((arm / "grade.json").read_text())["views"]["b"]
    if grade["n"] != 500 or not (arm / "complete").exists():
        raise ValueError("A completed frozen arm of 500 is required")
    rows, tracked = [], []
    anchors = {}
    if track:
        for r in json.loads(track.read_text())["seams"]:
            key = (r["id"], tuple(r["a"]), tuple(r["b"]), r["truth"])
            if key in anchors:
                raise ValueError("Duplicate source seam")
            anchors[key] = r
    for record in grade["per_record"]:
        sid = record["id"].split(":")[0]
        pattern = Pattern.load(arm / "gt" / (sid + ".pattern.json"))
        gt, pred = [
            ConstraintGraph.load(arm / k / (sid + ".constraints.json"))
            for k in ("gt", "pred")
        ]
        matched = {gold for _, gold in constraint_pr(pred, gt, types=TYPES)["matches"]}
        by_pair = {}
        for c in pred.constraints:
            if c.type in SEAM:
                by_pair.setdefault(_edge_key(c), c)
        counts = {"ease": [0, 0], "gather": [0, 0]}
        for g in gt.by_type("ease", "gather"):
            a, b = [tuple(g.args[k]) for k in ("a", "b")]
            la, lb = [pattern.edge(k).length() for k in (a, b)]
            ratio = max(la, lb) / max(min(la, lb), 1e-9)
            rule = "ease" if ratio <= RATIO_EASE_MAX else "gather"
            key = (record["id"], a, b, g.type)
            if rule == g.type and key not in anchors:
                continue
            c = by_pair.get(_edge_key(g))
            typed = c is not None and c.type == g.type
            entry = {
                "id": record["id"],
                "a": list(a),
                "b": list(b),
                "truth": g.type,
                "rule": rule,
                "observed_ratio": ratio,
                "gold_parameters": g.args,
                "predicted": c.type if c is not None else "missing",
                "predicted_parameters": c.args if c is not None else None,
                "same_direction": tuple(c.args["a"]) == a if typed else None,
                "full_match": g.id in matched,
            }
            if rule != g.type:
                counts[g.type][0] += g.id in matched
                counts[g.type][1] += 1
                rows.append(entry)
            if key in anchors:
                previous = anchors.pop(key)
                if previous["gold_parameters"] != json.loads(json.dumps(g.args)):
                    raise ValueError("Program declaration changed across frozen views")
                tracked.append(
                    {
                        **entry,
                        "previous_match": previous["full_match"],
                        "previous_type": previous["predicted"],
                        "previous_ratio": previous["observed_ratio"],
                    }
                )
        if counts != record["disagree"]:
            raise ValueError(f"Decoded seam counts differ from frozen grade on {sid}")
    summary = {}
    for kind in ("ease", "gather"):
        part = [s for s in rows if s["truth"] == kind]
        summary[kind] = {
            "seams": len(part),
            "garments": len({s["id"] for s in part}),
            "predicted_types": dict(Counter(s["predicted"] for s in part)),
            "type_and_direction": sum(s["same_direction"] is True for s in part),
            "full_match": sum(s["full_match"] for s in part),
        }
    if anchors:
        raise ValueError("Tracked seam missing in new view")
    obj = {"summary": summary, "seams": rows}
    if track:
        obj["tracked"] = tracked
        obj["match_transitions"] = {
            kind: dict(
                Counter(
                    f"{int(r['previous_match'])}_to_{int(r['full_match'])}"
                    for r in tracked
                    if r["truth"] == kind
                )
            )
            for kind in ("ease", "gather")
        }
    record_json(out, json.loads(json.dumps(obj)))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--track",
        type=Path,
        help="Follow every disagreement from another frozen view, even if the length threshold now agrees",
    )
    args = ap.parse_args()
    run(args.arm, args.out, args.track)
