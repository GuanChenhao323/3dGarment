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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit-train", type=int)
    parser.add_argument("--limit-val", type=int, default=500)
    args = parser.parse_args()
    edge_counts = defaultdict(Counter)
    panel_counts = defaultdict(Counter)
    totals = Counter()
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
                    counts, level = edge_counts[edge], "edge pair"
                elif panel in panel_counts:
                    counts, level = panel_counts[panel], "panel pair"
                else:
                    counts, level = totals, "global"
                levels[level] += 1
                label = max(LABELS, key=lambda t: counts[t])
                predicted.append([label, a, b])
            print(json.dumps({"id": row["id"], "text": json.dumps({"constraints": predicted})}), file=out)
    print(json.dumps({"train_records": train_n, "train_labels": totals, "edge_keys": len(edge_counts),
                      "panel_keys": len(panel_counts), "validation_records": len(validation),
                      "validation_backoff": levels}))


if __name__ == "__main__":
    main()
