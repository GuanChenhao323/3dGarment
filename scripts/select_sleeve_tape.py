"""Select one target measurement from candidate-only endpoint lengths."""

import argparse
import csv
from pathlib import Path


def key(r):
    return tuple(r[k] for k in ("cohort", "design", "ratio", "repeat"))


def reference_contrast(r):
    lo, hi = (r[f"draped_{k}_mm"] for k in ("low", "high"))
    return (
        abs(float(hi) - float(lo))
        if lo and hi and abs(float(hi) - float(lo)) >= 1e-6
        else -1
    )


def run(underarm, outer):
    def load(path):
        with path.open() as f:
            rows = list(csv.DictReader(f))
        lookup = {key(r): r for r in rows}
        if len(rows) != len(lookup):
            raise ValueError("Duplicate observation")
        return lookup

    first, second = load(underarm), load(outer)
    if first.keys() != second.keys():
        raise ValueError("Unpaired measurements")
    decisions = {}
    for k, a in first.items():
        b = second[k]
        values = (reference_contrast(a), reference_contrast(b))
        if decisions.setdefault(k[:2], values) != values:
            raise ValueError("Query must be fixed before observing a design")
        use_outer = values[1] > values[0]
        selected = b if use_outer else a
        if any(
            a.get(h) != b.get(h)
            for h in ("accepted", "reopened_joint", "constant_joint", "supplied_joint")
        ):
            raise ValueError("Changed control evidence")
        yield {
            **{
                h: a[h]
                for h in (
                    "cohort",
                    "design",
                    "ratio",
                    "repeat",
                    "accepted",
                    "reopened_joint",
                )
            },
            "underarm_contrast_mm": values[0],
            "outer_contrast_mm": values[1],
            "selected": "outer" if use_outer else "underarm",
            "reading_mm": selected["tape_mm"],
            "choice": selected["draped_choice"],
            "error_mm": selected["draped_error_mm"],
            "joint": selected["draped_joint"],
            "fixed_underarm": a["draped_joint"],
            "fixed_outer": b["draped_joint"],
            "constant": a.get("constant_joint", ""),
            "supplied": a.get("supplied_joint", ""),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("underarm", "outer", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    rows = list(run(args.underarm, args.outer))
    with args.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
