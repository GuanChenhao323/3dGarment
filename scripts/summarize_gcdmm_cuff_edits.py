"""Aggregate a bounded official-test prefix without exporting the external patterns or text."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def summarize(rows):
    seen = {(r["row"], r["side"]) for r in rows}
    if len(rows) != len(seen) or any(
        (k, s) not in seen for k, _ in seen for s in ("left", "right")
    ):
        raise ValueError("Duplicate or missing side")
    valid = [r for r in rows if r["status"] == "scored"]
    for status in sorted({r["status"] for r in rows}):
        group = [r for r in rows if r["status"] == status]
        yield {
            "subset": status,
            "method": "coverage",
            "wrists": len(group),
            "designs": len({r["row"] for r in group}),
        }
    cohorts = {
        "all": valid,
        "sleeve_text": [r for r in valid if r["sleeve_text"] == "1"],
        "other_text": [r for r in valid if r["sleeve_text"] == "0"],
    }
    for threshold in (0.1, 3, 6):
        cohorts[f"target_change_over_{threshold}mm"] = [
            r for r in valid if abs(float(r["width_change_mm"])) > threshold
        ]
    for name, group in cohorts.items():
        for method in ("keep_mm", "equal_mm", "observed_mm", "declared_mm"):
            by_design = defaultdict(list)
            for r in group:
                by_design[r["row"]].append(float(r[method]))
            errors = [v for pair in by_design.values() for v in pair]
            yield {
                "subset": name,
                "method": method,
                "wrists": len(errors),
                "designs": len(by_design),
                "mae_mm": mean(mean(values) for values in by_design.values())
                if errors
                else "",
                "max_mm": max(errors, default=""),
                "pass3": sum(v <= 3 for v in errors),
                "pass6": sum(v <= 6 for v in errors),
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with a.source.open() as f:
        rows = list(csv.DictReader(f))
    print(Counter(r["status"] for r in rows))
    with a.out.open("x", newline="") as f:
        writer = csv.DictWriter(
            f,
            [
                "subset",
                "method",
                "wrists",
                "designs",
                "mae_mm",
                "max_mm",
                "pass3",
                "pass6",
            ],
        )
        writer.writeheader()
        writer.writerows(summarize(rows))
