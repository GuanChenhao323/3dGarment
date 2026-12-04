"""Summarize the paired effect of removing both current sleeve parameters."""

import argparse
import csv
from statistics import median
from pathlib import Path


def summarize(rows):
    grades = {(int(r["rank"]), r["arm"], r["method"]): r for r in rows}
    arms = ("plain", "full", "mixed")
    methods = ("given", "measured")
    if set(grades) != {
        (n, a, m) for n in range(1, 19) for a in arms for m in methods
    } or len(rows) != len(grades):
        raise ValueError("Incomplete or duplicate case")
    for n in range(1, 19):
        for arm in arms:
            a, b = (grades[n, arm, m] for m in methods)
            if any(
                a[k] != b[k]
                for k in ("input_left", "input_right", "source", "receipt_available")
            ):
                raise ValueError("Different received geometry")
    for m in methods:
        for arm in (*arms, "all_three"):
            subset = [
                r
                for (_, a, k), r in grades.items()
                if k == m and (a == arm or arm == "all_three")
            ]
            failed = {int(r["rank"]) for r in subset if r["joint"] == "0"}
            errors = [float(r["repair_mm"]) for r in subset if r["repair_mm"]]
            residuals = [
                abs(float(r["estimated_" + side]) - float(r["input_" + side]))
                for r in subset
                for side in ("left", "right")
                if r["estimated_" + side]
            ]
            yield dict(
                method=m,
                arm=arm,
                designs=18,
                receipts=len(subset),
                available=sum(int(r["action_available"]) for r in subset),
                repair_pass=sum(int(r["repair"]) for r in subset),
                edit_pass=sum(int(r["edit"]) for r in subset),
                joint_receipts=sum(int(r["joint"]) for r in subset),
                joint_designs=18 - len(failed),
                failed_ranks=" ".join(map(str, sorted(failed))),
                median_repair_mm=median(errors) if errors else None,
                median_current_abs_error=median(residuals) if residuals else None,
                max_current_abs_error=max(residuals, default=None),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with a.scores.open(newline="") as f:
        rows = list(summarize(list(csv.DictReader(f))))
    with a.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
