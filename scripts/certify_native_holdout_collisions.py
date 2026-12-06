"""Infer separation of held-out native targets from distances to the same decoded cut."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def witness(rows, metric):
    chosen = []
    for row in sorted((r for r in rows if r[metric]), key=lambda r: float(r[metric])):
        if not chosen or float(row[metric]) - float(chosen[-1][metric]) > 6 + 1e-8:
            chosen.append(row)
    return chosen


def run(source, out):
    groups = defaultdict(list)
    with source.open(newline="") as f:
        for row in csv.DictReader(f):
            groups[row["method"], int(row["wire"])].append(row)
    result = []
    for (method, wire), rows in sorted(groups.items()):
        if len({(r["edition"], r["side"], r["decoded_length"]) for r in rows}) != 1:
            raise ValueError("Different reference actions behind one wire value")
        metric, selected = max(
            ((m, witness(rows, m)) for m in ("repair_mm", "edit_mm")),
            key=lambda pair: len(pair[1]),
        )
        for r in rows:
            result.append(
                {
                    "method": method,
                    "wire": wire,
                    "edition": r["edition"],
                    "side": r["side"],
                    "stratum": r["stratum"],
                    "metric": metric,
                    "distance_mm": r[metric],
                    "selected": int(r in selected),
                    "wire_count": len(rows),
                    "forced_failures": max(0, len(selected) - 1),
                    "observed_failures": sum(x["joint"] == "0" for x in rows),
                }
            )
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.source, a.out)
