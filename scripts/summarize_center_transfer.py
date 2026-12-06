"""Audit paired changes in CAD editing accuracy on the natural unilateral rosters."""

import argparse
import csv
from math import isfinite
from pathlib import Path
from statistics import median


def receipts(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    keys = {(int(x["rank"]), x["arm"]): x for x in rows}
    ranks = {i for i, arm in keys}
    if (
        not ranks
        or len(keys) != len(rows)
        or keys.keys() != {(i, a) for i in ranks for a in ("plain", "both_1.50")}
    ):
        raise ValueError(f"Missing or repeated source arm in {path}")
    return keys


def summarize(cohorts):
    results = []
    seen = set()
    for candidate, previous in cohorts:
        for path in (candidate, previous):
            if path.resolve() in seen:
                raise ValueError("Repeated input file")
            seen.add(path.resolve())
        new, old = receipts(candidate), receipts(previous)
        if new.keys() != old.keys():
            raise ValueError("Mismatched roster")
        for key, row in new.items():
            if any(
                row[a] != old[key][b]
                for a, b in (
                    ("endpoint_byte", "new_byte"),
                    ("mask", "mask"),
                    ("endpoint_pass", "joint"),
                    ("endpoint_repair_mm", "repair_mm"),
                    ("endpoint_edit_mm", "edit_mm"),
                )
            ):
                raise ValueError(f"Historical endpoint result changed at {key}")
            if row["center_pass"] not in ("0", "1") or row["endpoint_pass"] not in (
                "0",
                "1",
            ):
                raise ValueError("Invalid native grade")
        for i in sorted({k[0] for k in new}):
            arms = [new[i, a] for a in ("plain", "both_1.50")]
            if any(
                arms[0][k] != arms[1][k]
                for k in ("mask", "endpoint_byte", "center_byte")
            ):
                raise ValueError("Source record changed with later damage")
            ok = [
                all(r[m + "_pass"] == "1" for r in arms) for m in ("endpoint", "center")
            ]
            peaks = []
            for m in ("endpoint", "center"):
                fields = [r[m + "_edit_mm"] for r in arms]
                vals = [float(v) for v in fields if v]
                if any(not isfinite(v) or v < 0 for v in vals) or (
                    len(vals) < 2 and ok[len(peaks)]
                ):
                    raise ValueError("Invalid or missing edit distance")
                peaks.append(max(vals) if len(vals) == 2 else None)
            results.append((*ok, *peaks))
    deltas = [y - x for _, _, x, y in results if x is not None and y is not None]
    return {
        "garments": len(results),
        "endpoint": sum(x[0] for x in results),
        "center": sum(x[1] for x in results),
        "rescued": sum(not a and b for a, b, _, _ in results),
        "lost": sum(a and not b for a, b, _, _ in results),
        "complete_distance_pairs": len(deltas),
        "increased": sum(d > 1e-7 for d in deltas),
        "median_delta_mm": median(deltas) if deltas else None,
        "peak_edit_mm": [
            max((r[i] for r in results if r[i] is not None), default=None)
            for i in (2, 3)
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cohort",
        type=Path,
        action="append",
        nargs=2,
        required=True,
        metavar=("CENTER", "ENDPOINT"),
    )
    for k, v in summarize(p.parse_args().cohort).items():
        print(k, v)
