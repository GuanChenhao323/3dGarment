"""Report two-avatar native errors and the best single calibration profile chosen at export."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize(folder):
    roster = read(folder / "cohorts.csv")
    if len(roster) != 27 or len({(r["cohort"], r["position"]) for r in roster}) != 27:
        raise ValueError("Incomplete paired-body roster")
    eligible = {(r["cohort"], r["position"]) for r in roster if r["status"] == "scored"}
    grouped = defaultdict(dict)
    for r in read(folder / "errors.csv"):
        key = r["cohort"], r["position"], int(r["bits"])
        k = r["arm"], int(r["body"])
        if k in grouped[key]:
            raise ValueError("Duplicate paired result")
        grouped[key][k] = r
    if set(grouped) != {(c, p, b) for c, p in eligible for b in range(4)}:
        raise ValueError("Missing scored cell")
    arms = ("joint", "inverse", "ratio", "response0", "response1")
    stats = defaultdict(list)
    for (_, _, bits), byarm in grouped.items():
        if set(byarm) != {(arm, b) for arm in arms for b in range(2)}:
            raise ValueError("Missing body/control")
        best = min(
            ("response0", "response1"),
            key=lambda k: float(byarm[k, 0]["joint_domain_bound_mm"]),
        )
        for name in (*arms, "best_single_response"):
            arm = best if name == "best_single_response" else name
            for b in range(2):
                stats[bits, name].append(byarm[arm, b])
    for (bits, arm), rs in sorted(stats.items()):
        bounds = [float(r["joint_domain_bound_mm"]) for r in rs if r["body"] == "0"]
        yield {
            "bits": bits,
            "arm": arm,
            "designs": len(bounds),
            "queries": sum(int(r["queries"]) for r in rs),
            "within_3mm": sum(int(r["within_3mm"]) for r in rs),
            "worst_native_error_mm": max(float(r["max_native_error_mm"]) for r in rs),
            "entire_domain_within_3mm_designs": sum(x <= 3 for x in bounds),
            "worst_domain_bound_mm": max(bounds),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    rows = list(summarize(a.folder))
    with a.out.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
