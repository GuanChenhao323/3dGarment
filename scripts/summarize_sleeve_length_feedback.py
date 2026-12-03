"""Summarize the fixed-bit feedback experiment without pooling different input modes."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(rows):
    groups = defaultdict(list)
    missing = defaultdict(set)
    sources = set()
    for r in rows:
        key = r["history"], int(r["rank"]), r["mode"]
        sources.add(key)
        if r["status"] == "input_unavailable":
            missing[r["mode"]].add(key)
            continue
        if r["status"] != "scored":
            raise ValueError("Unknown evaluation status")
        groups[r["prior"], r["scheme"], int(r["bits"]), r["mode"]].append(r)
    if len(sources) != 72 or len(groups) != 60:
        raise ValueError("Incomplete fixed-budget grid")
    out = []
    for (prior, scheme, bits, mode), cases in sorted(groups.items()):
        values = [float(r["reach_error_mm"]) for r in cases]
        valid = {(r["history"], int(r["rank"]), mode) for r in cases}
        if (
            len(valid) != len(cases)
            or len(valid | missing[mode]) != 24
            or valid & missing[mode]
        ):
            raise ValueError("Missing or duplicated design")
        out.append(
            {
                "prior": prior,
                "scheme": scheme,
                "bits": bits,
                "mode": mode,
                "registered": 24,
                "available": len(cases),
                "reach_within_3mm": sum(x <= 3 for x in values),
                "median_error_mm": median(values),
                "maximum_error_mm": max(values),
                "whole": sum(int(r["whole"]) for r in cases),
            }
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("summary", type=Path)
    a = p.parse_args()
    with a.scores.open(newline="") as stream:
        result = summarize(csv.DictReader(stream))
    with a.summary.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=result[0])
        writer.writeheader()
        writer.writerows(result)
