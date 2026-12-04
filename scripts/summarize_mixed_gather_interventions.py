"""Summarize matched action grades and identify rescued and lost garment ranks."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(rows, reference):
    groups = defaultdict(dict)
    for row in rows:
        group = groups[row["method"]]
        n = int(row["rank"])
        if n in group:
            raise ValueError("Duplicate garment and method")
        group[n] = row
    base = groups[reference]
    if set(base) != set(range(1, 19)):
        raise ValueError("Reference must contain all 18 mixed designs")
    summary = []
    for name, group in groups.items():
        if set(base) != set(group) or any(
            r["source"] != base[n]["source"] for n, r in group.items()
        ):
            raise ValueError("Unpaired decisions")
        won = [n for n, r in group.items() if int(r["joint"]) > int(base[n]["joint"])]
        lost = [n for n, r in group.items() if int(r["joint"]) < int(base[n]["joint"])]
        bits = [int(r["record_bits"]) for r in group.values() if r.get("record_bits")]
        summary.append(
            dict(
                method=name,
                repair=sum(int(r["repair"]) for r in group.values()),
                edit=sum(int(r["edit"]) for r in group.values()),
                joint=sum(int(r["joint"]) for r in group.values()),
                won=" ".join(map(str, sorted(won))),
                lost=" ".join(map(str, sorted(lost))),
                median_repair_mm=median(float(r["repair_mm"]) for r in group.values()),
                median_edit_mm=median(float(r["edit_mm"]) for r in group.values()),
                total_record_bits=sum(bits) if len(bits) == 18 else None,
            )
        )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("reference")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with a.scores.open(newline="") as f:
        rows = summarize(csv.DictReader(f), a.reference)
    with a.out.open("w", newline="") as f:
        output = csv.DictWriter(f, fieldnames=rows[0])
        output.writeheader()
        output.writerows(rows)
