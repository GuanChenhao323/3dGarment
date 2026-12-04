"""Compute each observed tape pair's distance to a change in its nearest-template decision."""

import argparse
import csv
import math
from pathlib import Path


def margins(path):
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            a, b, x = (
                [float(row[prefix + "_" + t + "_mm"]) for t in ("short", "long")]
                for prefix in ("original", "alternate", "front")
            )
            da, db = math.dist(a, x), math.dist(b, x)
            if (
                max(
                    abs(da - float(row["raw_original_error_mm"])),
                    abs(db - float(row["raw_alternate_error_mm"])),
                )
                > 1e-8
            ):
                raise ValueError(
                    "Archived template scores differ from measured distances"
                )
            denom = 2 * sum(abs(i - j) for i, j in zip(a, b, strict=True))
            if denom == 0:
                raise ValueError("Coincident templates")
            signed = (db * db - da * da) / denom
            guess = "original" if signed > 0 else "alternate" if signed < 0 else "tie"
            if guess != row["raw_tape_guess"]:
                raise ValueError("Archived decision differs")
            yield {
                "study": path.stem,
                "case": row.get("method") or row["rank"],
                "decision": guess,
                "distance_gap_mm": abs(da - db),
                "reading_radius_mm": abs(signed),
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("studies", nargs="+", type=Path)
    args = p.parse_args()
    rows = [r for path in args.studies for r in margins(path)]
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
