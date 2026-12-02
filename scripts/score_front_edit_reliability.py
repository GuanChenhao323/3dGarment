"""Test fixed front-depth acceptance thresholds against paired, executed CAD outcomes."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def key(row):
    return tuple(row[k] for k in ("cohort", "design", "ratio", "repeat"))


def difference(first, second):
    return abs(float(first) - float(second)) if first != "" and second != "" else None


def score(reliability, baseline):
    groups = defaultdict(list)
    paired = {(key(r), r["method"]): r for r in baseline}
    for r in reliability:
        original = paired[key(r), "front_sleeves_cross"]
        error = difference(r["choice"], original["choice"])
        if r["method"] == "cross" and (
            r["joint"] != original["joint"]
            or bool(r["choice"]) != bool(original["choice"])
            or (error is not None and error >= 1e-12)
        ):
            raise ValueError("Unweighted action or CAD result failed replay")
        groups[r["method"], r["cohort"]].append(
            {
                **r,
                "mean_cross_gap": difference(
                    original["choice"], paired[key(r), "front_sleeves_mean"]["choice"]
                ),
                "whole_sleeve_gap": difference(
                    original["choice"], paired[key(r), "front_whole_cross"]["choice"]
                ),
            }
        )
    for method in ("cross", "weighted_cross"):
        calibration = groups[method, "original"]
        test = groups[method, "replication"]
        if any(
            len(g) != 40 or len({key(r) for r in g}) != 40 for g in (calibration, test)
        ):
            raise ValueError("Incomplete comparisons")
        for cue in (
            "side_gap",
            "relative_residual",
            "mean_cross_gap",
            "whole_sleeve_gap",
        ):
            values = [float(r[cue]) for r in calibration if r[cue] not in (None, "")]
            limit = median(values) if values else None
            for r in test:
                accepted = bool(
                    limit is not None
                    and r[cue] not in (None, "")
                    and float(r[cue]) <= limit
                    and r["choice"]
                )
                source = int(paired[key(r), "supplied"]["joint"])
                yield {
                    "design": r["design"],
                    "ratio": r["ratio"],
                    "repeat": r["repeat"],
                    "method": method,
                    "cue": cue,
                    "threshold": limit,
                    "score": r[cue],
                    "accepted": int(accepted),
                    "joint": int(r["joint"]),
                    "supplied_joint": source,
                    "routed_joint": int(r["joint"]) if accepted else source,
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("reliability", "paired", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    rows = list(score(load(a.reliability), load(a.paired)))
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
