"""Map which candidate ratios actually pass re-opened CAD at each of five targets."""

import argparse
import csv
from pathlib import Path

from edit_matched_cap_intents import read
from measure_front_edit_disagreement import file_functions


def run(a):
    a.references = a.root / "references"
    a.fields = a.root / "midpoint_replication/fields"
    ids = read(a.fields / "protocol.json")["cases"]
    with a.paired.open() as f:
        observations = [
            r
            for r in csv.DictReader(f)
            if r["cohort"] == "replication" and r["method"] == "front_sleeves_cross"
        ]
    if len(ids) != 4 or len(observations) != 40:
        raise ValueError("Unexpected second cohort")
    for rank in (3, 4):
        _, grade = file_functions(a, ids[rank - 1])
        for truth in (1.0, 1.05, 1.10, 1.15, 1.2):
            estimates = [
                r
                for r in observations
                if int(r["design"]) == rank and float(r["ratio"]) == truth
            ]
            if {int(r["repeat"]) for r in estimates} != {0, 1} or len(estimates) != 2:
                raise ValueError("Incomplete target starts")
            values = [("grid", None, k / 200) for k in range(200, 241)]
            values.extend(
                ("observed", int(r["repeat"]), float(r["choice"])) for r in estimates
            )
            for mode, i, value in values:
                error, passed = grade(value, truth)
                yield {
                    "design": rank,
                    "ratio": truth,
                    "kind": mode,
                    "repeat": i,
                    "choice": value,
                    "max_error_mm": error,
                    "joint": passed,
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dataset", "paired", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    rows = list(run(a))
    if len(rows) != 430:
        raise ValueError("Incomplete native CAD tolerance grid")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
