"""Audit seam type substitution on known stitch pairs, including missing or ambiguous predictions."""
import argparse
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import numpy as np

TYPES = {"seam_equal", "ease", "gather"}


def edge_map(text):
    result = defaultdict(list)
    for row in json.loads(text)["constraints"]:
        if row[0] in TYPES:
            pair = tuple(sorted((tuple(row[1]), tuple(row[2]))))
            result[pair].append(row[0])
    return result


def read_predictions(path):
    rows = {}
    for line in Path(path).open():
        row = json.loads(line)
        if row["id"] in rows:
            raise ValueError("Repeated prediction id")
        rows[row["id"]] = row["text"]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("records", "rule", "model", "out"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--visible-only", action="store_true",
                        help="Score only declared targets whose pair is present in the input stitches")
    args = parser.parse_args()
    with open(args.records) as stream:
        records = [json.loads(line) for line in islice(stream, args.limit)]
    ids = {r["id"] for r in records}
    assert len(ids) == args.limit
    predictions = {"rule": read_predictions(args.rule), "model": read_predictions(args.model)}
    assert all(set(rows) == ids for rows in predictions.values())
    aggregate = {arm: Counter() for arm in predictions}
    samples = []
    coverage = Counter()
    for record in records:
        truth = edge_map(record["messages"][-1]["content"][0]["text"])
        assert all(len(labels) == 1 for labels in truth.values())
        visible = {tuple(sorted((tuple(s[0]), tuple(s[1]))))
                   for s in json.loads(record["geometry_text"])["stitches"]}
        coverage["shared"] += len(visible & truth.keys())
        coverage["visible_only"] += len(visible - truth.keys())
        coverage["target_only"] += len(truth.keys() - visible)
        coverage["garments_with_target_only"] += bool(truth.keys() - visible)
        if args.visible_only:
            truth = {key: labels for key, labels in truth.items() if key in visible}
        row = {"id": record["id"]}
        for arm, values in predictions.items():
            try:
                predicted = edge_map(values[record["id"]])
                absent = "missing"
            except (KeyError, TypeError, IndexError, ValueError):
                predicted = {}
                absent = "unparseable"
            counts = Counter()
            for pair, (label,) in truth.items():
                returned = predicted.get(pair, [])
                output = returned[0] if len(returned) == 1 else ("multiple" if returned else absent)
                counts[f"{label}>{output}"] += 1
            aggregate[arm].update(counts)
            row[arm] = counts
        samples.append(row)
    intervals = {}
    rng = np.random.default_rng(0)
    draws = rng.integers(len(samples), size=(2000,len(samples)))
    for target in sorted(TYPES):
        dest = {"ease","gather"} if target == "seam_equal" else {"seam_equal"}
        rates = {}
        for arm in predictions:
            ns = np.array([sum(v for k,v in row[arm].items() if k.startswith(target+">")) for row in samples])
            errs = np.array([sum(row[arm][target+">"+t] for t in dest) for row in samples])
            denom = ns[draws].sum(axis=1)
            rates[arm] = errs[draws].sum(axis=1)/np.where(denom,denom,np.nan)
        intervals[target] = np.nanpercentile(100*(rates["model"]-rates["rule"]),[2.5,97.5]).tolist()
    Path(args.out).write_text(json.dumps({"confusions":aggregate,"paired_95pp":intervals,
                                         "visible_only":args.visible_only,"coverage":coverage,
                                         "records":samples},indent=1))
    for arm,c in aggregate.items():
        for label in sorted(TYPES):
            print(arm,label,{k.split(">")[1]:v for k,v in c.items() if k.startswith(label+">")})
    print("Paired model minus rule intervals (pp)",intervals)


if __name__ == "__main__":
    main()
