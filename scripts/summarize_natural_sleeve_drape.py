"""Pair the old and class-conditioned output on each incoming paper and intended target, retaining contact failures."""

import argparse
import csv
from itertools import product
from pathlib import Path
from statistics import mean


def run(a):
    with a.scores.open(newline="") as f:
        rows = list(csv.DictReader(f))
    index = {
        (x["method"], x["receipt"], x["history"], x["target"], int(x["start"])): x
        for x in rows
    }
    types = ("plain", "gather")
    if len(index) != len(rows) or set(index) != set(
        product(("old", "declared"), types, types, types, (0, 1))
    ):
        raise ValueError("Incomplete selective drape crossover")
    groups = []
    for view, h in product(types, repeat=2):
        summary = {"receipt": view, "history": h}
        for m in ("old", "declared"):
            pair = [index[m, view, h, h, i] for i in (0, 1)]
            other = "gather" if h == "plain" else "plain"
            alt = [index[m, view, h, other, i] for i in (0, 1)]

            def valid(vals):
                return all(x["quality"] == "1" and x["cap_distance_mm"] for x in vals)

            summary[m + "_valid_starts"] = sum(int(x["quality"]) for x in pair)
            summary[m + "_flat_repair"] = int(
                all(x["flat_repair"] == "1" for x in pair)
            )
            summary[m + "_flat_edit"] = int(all(x["flat_edit"] == "1" for x in pair))
            summary[m + "_cap_mm"] = (
                mean(float(x["cap_distance_mm"]) for x in pair) if valid(pair) else None
            )
            summary[m + "_alternative_minus_intended_mm"] = (
                mean(
                    float(y["cap_distance_mm"]) - float(x["cap_distance_mm"])
                    for x, y in zip(pair, alt, strict=True)
                )
                if valid(pair) and valid(alt)
                else None
            )
        summary["old_minus_declared_mm"] = (
            summary["old_cap_mm"] - summary["declared_cap_mm"]
            if None not in (summary["old_cap_mm"], summary["declared_cap_mm"])
            else None
        )
        groups.append(summary)
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(groups[0]))
        w.writeheader()
        w.writerows(groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("out", type=Path)
    run(p.parse_args())
