"""Validation control: predict a seam label from training frequencies of known stitch references."""
import argparse
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

LABELS = ("seam_equal", "ease", "gather")


def keys(a, b):
    sides = tuple(sorted((tuple(a), tuple(b))))
    return sides, tuple(sorted((a[0], b[0])))


def median_counted(hist):
    # Lower empirical median. Frequencies retain the original serialized precision.
    threshold = (sum(hist.values()) + 1) // 2
    seen = 0
    for value, freq in sorted(hist.items()):
        seen += freq
        if seen >= threshold:
            return value
    raise ValueError("Empty parameter distribution")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit-train", type=int)
    parser.add_argument("--limit-val", type=int, default=500)
    parser.add_argument("--parameters", action="store_true",
                        help="Predict side by plurality and parameter by median conditional on type and side")
    args = parser.parse_args()
    edge_counts = defaultdict(Counter)
    panel_counts = defaultdict(Counter)
    totals = Counter()
    parameters = defaultdict(lambda: defaultdict(Counter))
    with args.validation.open() as stream:
        validation = list(map(json.loads, islice(stream, args.limit_val)))
    assert len(validation) == args.limit_val
    held_designs = {r["design_id"] for r in validation}
    train_n = 0
    with args.train.open() as stream:
        for row in map(json.loads, islice(stream, args.limit_train)):
            if row["split"] != "train" or row["design_id"] in held_designs:
                raise ValueError("Training split or design overlap")
            train_n += 1
            for c in json.loads(row["messages"][-1]["content"][0]["text"])["constraints"]:
                if c[0] in LABELS:
                    edge, panel = keys(c[1], c[2])
                    edge_counts[edge][c[0]] += 1
                    panel_counts[panel][c[0]] += 1
                    totals[c[0]] += 1
                    if args.parameters and c[0] != "seam_equal":
                        direction = int(tuple(c[1]) == edge[1])
                        for category in (("edge pair", edge), ("panel pair", panel), ("global", ())):
                            parameters[category, c[0]][direction][float(c[3])] += 1
    if not totals:
        raise ValueError("No training labels")
    levels = Counter()
    with args.out.open("x") as out:
        for row in validation:
            assert row["split"] == "val"
            predicted = []
            for a, b, *_ in json.loads(row["geometry_text"])["stitches"]:
                edge, panel = keys(a, b)
                if edge in edge_counts:
                    counts, level, group = edge_counts[edge], "edge pair", edge
                elif panel in panel_counts:
                    counts, level, group = panel_counts[panel], "panel pair", panel
                else:
                    counts, level, group = totals, "global", ()
                levels[level] += 1
                label = max(LABELS, key=lambda t: counts[t])
                if args.parameters and label != "seam_equal":
                    sides = parameters[(level, group), label]
                    direction = max(sorted(sides), key=lambda d: sum(sides[d].values()))
                    predicted.append([label, edge[direction], edge[1 - direction], median_counted(sides[direction])])
                else:
                    predicted.append([label, a, b])
            print(json.dumps({"id": row["id"], "text": json.dumps({"constraints": predicted})}), file=out)
    print(json.dumps({"train_records": train_n, "train_labels": totals, "edge_keys": len(edge_counts),
                      "panel_keys": len(panel_counts), "validation_records": len(validation),
                      "validation_backoff": levels}))


if __name__ == "__main__":
    main()
