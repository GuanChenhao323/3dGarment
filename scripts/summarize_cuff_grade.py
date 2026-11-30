"""Aggregate paired cuff measurements at the design level, retaining unavailable endpoints."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


def summarize(path, target):
    with path.open() as f:
        groups = defaultdict(list)
        for row in csv.DictReader(f):
            groups[row["position"], row["repair"], row["rule"]].append(row)
    totals = []
    for (position, repair, rule), group in groups.items():
        if {(x["side"], x["change"]) for x in group} != {
            (s, c) for s in ("left", "right") for c in ("0.9", "1.1")
        } or len(group) != 4:
            raise ValueError("Incomplete wrist or edit direction")
        result = {
            "position": position,
            "repair": repair,
            "rule": rule,
            "wrist_bound_targets": sum(int(x["native_at_wrist"]) for x in group),
            "baseline_redraft_max_mm": max(
                float(x["baseline_redraft_max_mm"]) for x in group
            ),
        }
        for key in (
            "width_error_mm",
            "untreated_width_error_mm",
            "cuff_outline_max_mm",
            "lower_ratio_error",
        ):
            values = [float(x[key]) for x in group if x[key]]
            if len(values) not in (0, 4):
                raise ValueError("Mixed sleeve topology across wrists or edits")
            result[key] = mean(values) if values else ""
        totals.append(result)
    with target.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(totals[0]))
        w.writeheader()
        w.writerows(totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paired", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    summarize(a.paired, a.out)
