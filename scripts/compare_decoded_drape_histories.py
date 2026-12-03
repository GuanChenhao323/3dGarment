"""Pair each sleeve drape with its counterfactual message and native target, at a fixed start."""

import argparse
import csv
import math
from itertools import product
from pathlib import Path

HISTORIES = ("plain", "gather")


def distances(source):
    keys = set(product(HISTORIES, HISTORIES, HISTORIES, ("0", "1")))
    indexed = {}
    for r in source:
        key = tuple(r[k] for k in ("receipt", "history", "target", "start"))
        if key in indexed or key not in keys:
            raise ValueError("Unexpected or duplicate drape pair")
        indexed[key] = r
    if indexed.keys() != keys:
        raise ValueError("Include both starts and all target-message combinations")

    def margin(a, b):
        if not all(float(row["quality"]) == 1 for row in (a, b)):
            return None
        x, y = (float(row["cap_distance_mm"]) for row in (a, b))
        if not all(math.isfinite(v) and v >= 0 for v in (x, y)):
            raise ValueError("Invalid admitted curve distance")
        return y - x

    for receipt, h, i in product(HISTORIES, HISTORIES, ("0", "1")):
        other = next(k for k in HISTORIES if k != h)
        same = indexed[receipt, h, h, i]
        flipped = indexed[receipt, other, h, i]
        alternate = indexed[receipt, h, other, i]
        for row in (same, flipped, alternate):
            if not (row["flat_repair"] == "1" and row["flat_edit"] == "1"):
                raise ValueError(
                    "Unexpected failure before registered drape comparison"
                )
        if same["reference_repeat_mm"] != flipped["reference_repeat_mm"]:
            raise ValueError("Changed target repeat")
        yield {
            "receipt": receipt,
            "history": h,
            "start": i,
            "candidate": same["reused"],
            "desired_distance_mm": same["cap_distance_mm"],
            "flipped_message_distance_mm": flipped["cap_distance_mm"],
            "alternative_target_distance_mm": alternate["cap_distance_mm"],
            "desired_reference_repeat_mm": same["reference_repeat_mm"],
            "alternative_reference_repeat_mm": alternate["reference_repeat_mm"],
            "desired_quality": same["quality"],
            "flipped_quality": flipped["quality"],
            "alternative_quality": alternate["quality"],
            "correct_message_advantage_mm": margin(same, flipped),
            "intended_target_advantage_mm": margin(same, alternate),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with a.scores.open(newline="") as f:
        rows = list(distances(csv.DictReader(f)))
    with a.out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
