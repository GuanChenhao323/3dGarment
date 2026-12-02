"""Emulate a designer choosing between two existing sleeve repairs using one bit."""

import argparse
import csv
from pathlib import Path

from edit_matched_cap_intents import read
from measure_front_edit_disagreement import file_functions


def run(a):
    a.references = a.root / "references"
    a.fields = a.root / "midpoint_replication/fields"
    ids = read(a.fields / "protocol.json")["cases"]
    with a.evidence.open() as f:
        entries = [r for r in csv.DictReader(f) if r["cohort"] == "replication"]
    for rank, gid in enumerate(ids, 1):
        _, grade = file_functions(a, gid)
        rows = [r for r in entries if int(r["design"]) == rank]
        if len(rows) != 10 or len({(r["ratio"], r["repeat"]) for r in rows}) != 10:
            raise ValueError("Incomplete two-choice replay")
        for r in rows:
            truth = float(r["ratio"])
            choices = [float(r[k]) if r[k] else None for k in ("left", "right")]
            passed = [grade(v, truth)[1] if v is not None else 0 for v in choices]
            # A fixed tie order also covers a missing side. The writer sees only
            # the authored ratio and the two offered numeric settings.
            winner = min(
                range(2),
                key=lambda i: (
                    float("inf") if choices[i] is None else abs(choices[i] - truth)
                ),
            )
            auto = int(r["reopened_joint"])
            ask = r["accepted"] == "0"
            yield {
                **{
                    k: r[k]
                    for k in (
                        "design",
                        "ratio",
                        "repeat",
                        "left",
                        "right",
                        "repair_gap_mm",
                        "edit_gap_mm",
                    )
                },
                "ask": int(ask),
                "auto_joint": auto,
                "left_joint": passed[0],
                "right_joint": passed[1],
                "source_bit": winner if ask else "",
                "chosen_joint": passed[winner],
                "with_bit": passed[winner] if ask else auto,
                "with_best_offered": max(passed) if ask else auto,
                "with_authored_ratio": int(r["supplied_joint"]) if ask else auto,
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dataset", "evidence", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    rows = list(run(a))
    if len(rows) != 40:
        raise ValueError("Expected four validation garments")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
