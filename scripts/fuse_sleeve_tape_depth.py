"""Project a front-depth estimate into the coefficient interval of one rounded tape."""

import argparse
import csv
from pathlib import Path

from bound_sleeve_tape import load
from edit_matched_cap_intents import read
from measure_front_edit_disagreement import file_functions
from select_sleeve_tape import key


def interval(low, high, reading):
    if not all((low, high, reading)):
        return None
    lo, hi, y = float(low), float(high), float(reading)
    if abs(hi - lo) < 1e-6:
        return (1.0, 1.2) if abs(y - lo) <= 2.5 else None
    left, right = sorted(
        1 + 0.2 * (y + delta - lo) / (hi - lo) for delta in (-2.5, 2.5)
    )
    left, right = max(1.0, left), min(1.2, right)
    return (left, right) if left <= right else None


def run(a):
    a.references = a.root / "references"
    depth = load(a.depth)
    with a.tape.open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["cohort"] != "remaining" and r["method"] == "transport"
        ]
    if len(rows) != 80 or {key(r) for r in rows} != depth.keys():
        raise ValueError("Inconsistent paired measurements")
    for cohort, folder in (
        ("original", "field_interior_replay"),
        ("replication", "midpoint_replication/fields"),
    ):
        a.fields = a.root / folder
        for rank, gid in enumerate(read(a.fields / "protocol.json")["cases"], 1):
            _, grade = file_functions(a, gid)
            for r in rows:
                if (r["cohort"], int(r["design"])) != (cohort, rank):
                    continue
                d = depth[key(r)]
                side = r["selected"]
                bounds = interval(
                    r[side + "_low_mm"], r[side + "_high_mm"], r["reading_mm"]
                )
                original = float(d["choice"]) if d["choice"] else None
                truth = float(r["ratio"])
                value = original
                if bounds is not None:
                    value = (
                        sum(bounds) / 2
                        if value is None
                        else min(max(value, bounds[0]), bounds[1])
                    )
                error, passed = grade(value, truth) if value is not None else (None, 0)
                base = int(d["reopened_joint"])
                if value == original and passed != base:
                    raise ValueError("Unchanged CAD failed replay")
                yield {
                    **{
                        k: r[k]
                        for k in (
                            "cohort",
                            "design",
                            "ratio",
                            "repeat",
                            "selected",
                            "accepted",
                            "reading_mm",
                        )
                    },
                    "low": bounds[0] if bounds else None,
                    "high": bounds[1] if bounds else None,
                    "contains_truth": int(
                        bounds is not None
                        and bounds[0] - 1e-10 <= truth <= bounds[1] + 1e-10
                    ),
                    "depth_choice": original,
                    "choice": value,
                    "error_mm": error,
                    "depth_joint": base,
                    "tape_joint": r["joint"],
                    "joint": passed,
                    "referral_joint": base if d["accepted"] == "1" else passed,
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dataset", "depth", "tape", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    rows = list(run(a))
    if len(rows) != 80:
        raise ValueError("Incomplete fusion cohorts")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
