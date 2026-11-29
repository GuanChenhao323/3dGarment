"""Supervised local geometry control for known stitch correspondences."""

import argparse
from array import array
from collections import Counter, defaultdict
from itertools import islice
import json
from math import isfinite, log
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from compare_visible_repairs import length_relation, pair
from panel_pair_prior import LABELS


def observation(a, b, la, lb):
    key = pair(a, b)
    x, y = (la, lb) if tuple(a) == key[0] else (lb, la)
    if min(x, y) <= 0 or not isfinite(x + y):
        return key, None
    return key, (log(x / y), (log(x) + log(y)) / 2)


def build(train, held_out, limit, neutral_only=False):
    samples = defaultdict(lambda: array("d"))
    designs = {}
    count = 0
    with train.open() as stream:
        for record in map(json.loads, islice(stream, limit)):
            if record["split"] != "train" or record["design_id"] in held_out:
                raise ValueError("Invalid training split or design overlap")
            if neutral_only:
                if record["meta"].get("perturb_geometry"):
                    raise ValueError("Expected clean training for the matched comparison")
                if "__default_body__" not in record["id"] or record["design_id"] in designs:
                    continue
            design = designs.setdefault(record["design_id"], len(designs))
            labels = {
                pair(*c[1:3]): c
                for c in json.loads(record["messages"][-1]["content"][0]["text"])["constraints"]
                if c[0] in LABELS
            }
            for a, b, _, la, lb in json.loads(record["geometry_text"])["stitches"]:
                key, features = observation(a, b, la, lb)
                c = labels[key]
                if features is not None:
                    samples[key].extend(
                        (
                            *features,
                            LABELS.index(c[0]),
                            int(tuple(c[1]) == key[1]),
                            float(c[3]) if len(c) > 3 else 0.0,
                            design,
                        )
                    )
            count += 1
    index = {}
    for key, buf in samples.items():
        data = np.frombuffer(buf).reshape(-1, 6)
        # Fit feature scales only on training rows within the same panel/edge key.
        q = np.quantile(data[:, :2], [0.25, 0.75], axis=0)
        scale = np.maximum(q[1] - q[0], [0.01, 0.05])
        index[key] = (cKDTree(data[:, :2] / scale), scale, data)
    print(json.dumps({"training_rows": count, "designs": len(designs), "keys": len(index)}), flush=True)
    return index


def nearest_designs(index, features, votes):
    tree, scale, data = index
    count = min(tree.n, votes * 2)
    query = np.asarray(features) / scale
    while True:
        distances, ids = tree.query(query, k=count)
        neighbors = {}
        for distance, i in sorted(zip(np.atleast_1d(distances), np.atleast_1d(ids))):
            neighbors.setdefault(int(data[i, 5]), (distance, i))
        if len(neighbors) >= votes or count == tree.n:
            ordered = sorted(neighbors.values())
            cutoff = ordered[min(votes, len(ordered)) - 1][0]
            # Include every boundary tie, then break ties by training row order.
            if count < tree.n and np.atleast_1d(distances)[-1] <= cutoff:
                count = min(tree.n, count * 2)
                continue
            return data[[i for _, i in ordered[:votes]]]
        count = min(tree.n, count * 2)


def predict(index, stitch):
    a, b, _, la, lb = stitch
    key, features = observation(a, b, la, lb)
    if features is None or key not in index:
        return length_relation(a, b, la, lb), True
    neighbors = nearest_designs(index[key], features, votes=15)
    label = int(np.bincount(neighbors[:, 2].astype(int)).argmax())
    if LABELS[label] == "seam_equal":
        return [LABELS[label], *key], False
    same = neighbors[neighbors[:, 2] == label]
    direction = int(np.bincount(same[:, 3].astype(int)).argmax())
    value = float(np.median(same[same[:, 3] == direction, 4]))
    return [LABELS[label], key[direction], key[1 - direction], round(value, 6)], False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--view", type=Path, nargs=2, action="append", required=True, metavar=("VAL", "OUT"))
    ap.add_argument("--train-limit", type=int)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--roster", type=Path)
    ap.add_argument("--neutral-only", action="store_true", help="Use one neutral clean pattern per distinct training design")
    args = ap.parse_args()
    views = []
    held_out = set()
    for path, out in args.view:
        if args.roster:
            from evaluate_contextual_seam_lengths import selected_rows
            rows = list(selected_rows(path, None, set(json.loads(args.roster.read_text())["ids"])).values())
        else:
            with path.open() as f:
                rows = list(map(json.loads, islice(f, args.limit)))
        if len({r["id"] for r in rows}) != args.limit or any(r["split"] != "val" for r in rows):
            raise ValueError("Invalid validation view")
        held_out.update(r["design_id"] for r in rows)
        views.append((rows, out))
    index = build(args.train, held_out, args.train_limit, args.neutral_only)
    for rows, out in views:
        counts = Counter()
        with out.open("x") as stream:
            for row in rows:
                constraints = []
                for stitch in json.loads(row["geometry_text"])["stitches"]:
                    relation, fallback = predict(index, stitch)
                    constraints.append(relation)
                    counts["seen" if not fallback else "fallback"] += 1
                print(
                    json.dumps({"id": row["id"], "text": json.dumps({"constraints": constraints})}),
                    file=stream,
                )
        print(json.dumps({"out": str(out), **counts}), flush=True)


if __name__ == "__main__":
    main()
