"""Check external-edit evaluation IDs against the actual frozen training manifest in one pass."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def check(cases, validation, training):
    with cases.open() as f:
        ranks = {
            int(r["position"]) for r in csv.DictReader(f) if r["status"] == "scored"
        }
    with validation.open() as f:
        samples = [json.loads(line) for i, line in enumerate(f, 1) if i in ranks]
    if len(samples) != len(ranks) or not samples:
        raise ValueError("Missing scored validation designs")
    keys = ("id", "design_id")
    target = {key: {v[key] for v in samples} for key in keys}
    common = {key: set() for key in keys}
    digest = hashlib.sha256()
    count = 0
    with training.open("rb") as f:
        for line in f:
            digest.update(line)
            train = json.loads(line)
            for key in keys:
                if train[key] in target[key]:
                    common[key].add(train[key])
            count += 1
    return {
        "matched_validation_designs": len(ranks),
        "training_rows": count,
        "training_sha256": digest.hexdigest(),
        "overlapping_row_ids": len(common["id"]),
        "overlapping_design_ids": len(common["design_id"]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "validation", "training", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    result = check(a.cases, a.validation, a.training)
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, result)
        w.writeheader()
        w.writerow(result)
