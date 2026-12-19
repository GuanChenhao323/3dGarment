"""Recount final paired losses and cross-check all published body controls."""

import argparse
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from predict_stitch_program import read
from released_waist import verify

STUDIES = (
    (
        "released_waist",
        "released",
        "60e174d1c031b070afb41c1ab101e78cefb9c4504b2f85905b2e334f2fce6243",
    ),
    (
        "neutral_assembly",
        "neutral",
        "5ccfdd5f8e93bfb202321a82f145babb8fbb16080575a1a01fa86815d15db8f1",
    ),
)


def recount(rows, condition):
    if any(r["arm"] != "source" or not r[condition] for r in rows) or len(
        {r["rank"] for r in rows}
    ) != len(rows):
        raise ValueError("Incomplete pairs")

    def lost(record):
        return record["opening"]["states"]["239"]["top"] < 35

    counts = Counter((lost(r["original"]), lost(r[condition])) for r in rows)
    return {
        "condition": condition,
        "n": len(rows),
        "both_fell": counts[True, True],
        "no_longer_fell": counts[True, False],
        "new_fall": counts[False, True],
        "neither_fell": counts[False, False],
    }


def check(root, write):
    table = []
    baseline = None
    for study, condition, expected in STUDIES:
        folder = root / study
        if verify(folder, study) != expected:
            raise ValueError("Changed simulation archive")
        data = read(folder / "results.json")
        current = [(r["rank"], r["original"]) for r in data]
        if len(data) != 7 or (baseline and baseline != current):
            raise ValueError("Changed cohort")
        baseline = current
        table.append(recount(data, condition))
    path = folder.parent / "body_pairs.csv" if write else Path("reports/body_pairs.csv")
    if write and not path.exists():
        with path.open("xb") as f:
            f.write(render(table))
    if path.read_bytes() != render(table):
        raise ValueError("Changed paired table")
    print(path.read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--write", action="store_true")
    check(**vars(p.parse_args()))
