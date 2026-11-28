"""Count exact collisions in local seam observations among distinct validation designs."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

from compare_visible_repairs import SEAMS, pair
from intent_confusion import edge_map, read_predictions


def load_arm(path, expected_ids):
    raw = read_predictions(path)
    if set(raw) != expected_ids:
        raise ValueError(f"Prediction IDs differ in {path}")
    arm = {}
    for gid, prediction in raw.items():
        try:
            arm[gid] = edge_map(prediction)
        except (KeyError, ValueError, TypeError, IndexError):
            arm[gid] = {}
    return arm


def score_group(rows, arm):
    correct = {(row[0], row[-1][0]) for row in rows if arm[row[1]].get(row[2]) == [row[-1][0]]}
    scores = [arm[row[1]].get(row[2]) == [row[-1][0]] for row in rows]
    return {
        "observations_correct": sum(scores),
        "keys_all_correct": int(all(scores)),
        "keys_resolving_distinct_labels_on_distinct_designs": int(
            any(a != b and x != y for a, x in correct for b, y in correct)
        ),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--arm", nargs=2, metavar=("NAME", "PREDICTIONS"), action="append", default=[])
    args = ap.parse_args()
    groups = {name: defaultdict(list) for name in ("lengths", "named_lengths")}
    with args.records.open() as stream:
        records = list(map(json.loads, islice(stream, 500)))
    if len({r["id"] for r in records}) != 500:
        raise ValueError("Expected the complete frozen 500 validation records")
    ids = {r["id"] for r in records}
    arms = {name: load_arm(path, ids) for name, path in args.arm}
    if len(arms) != len(args.arm):
        raise ValueError("Repeated arm")
    for r in records:
        labels = {
            pair(*c[1:3]): c
            for c in json.loads(r["messages"][-1]["content"][0]["text"])["constraints"]
            if c[0] in SEAMS
        }
        for a, b, _, la, lb in json.loads(r["geometry_text"])["stitches"]:
            sides = pair(a, b)
            c = labels[sides]
            lengths = (la, lb) if tuple(a) == sides[0] else (lb, la)
            row = (r["design_id"], r["id"], sides, lengths, c)
            groups["lengths"][tuple(sorted(lengths))].append(row)
            groups["named_lengths"][sides, lengths].append(row)
    results = {}
    for name, table in groups.items():
        conflicting = 0
        lower_bound = 0
        observations = 0
        examples = []
        scores = {name: Counter() for name in arms}
        confusions = {name: Counter() for name in arms}
        for rows in table.values():
            counts = Counter(r[-1][0] for r in rows)
            if len(counts) <= 1 or len({r[0] for r in rows}) <= 1:
                continue
            conflicting += 1
            observations += len(rows)
            lower_bound += len(rows) - max(counts.values())
            for method, arm in arms.items():
                scores[method].update(score_group(rows, arm))
                for _, gid, sides, _, declaration in rows:
                    predicted = arm[gid].get(sides, [])
                    label = predicted[0] if len(predicted) == 1 else "missing_or_multiple"
                    confusions[method][declaration[0] + ">" + label] += 1
            if len(examples) < 5:
                first = rows[0]
                other = next((r for r in rows if r[0] != first[0] and r[-1][0] != first[-1][0]), None)
                if other is not None:
                    examples.append([first, other])
        results[name] = {
            "keys": len(table),
            "cross_design_conflicting_keys": conflicting,
            "observations_in_conflicts": observations,
            "unavoidable_type_errors_at_least": lower_bound,
            "examples": examples,
            "predictions_on_conflicts": scores,
            "type_confusion_on_conflicts": confusions,
        }
    with args.out.open("x") as f:
        json.dump(
            {
                "garments": len(records),
                "visible_seams": sum(map(len, groups["lengths"].values())),
                "features": results,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
