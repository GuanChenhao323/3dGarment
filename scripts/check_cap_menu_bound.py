"""Test the CAD ceiling of five discrete actions halfway between their settings."""

import argparse
import csv
from pathlib import Path

from edit_matched_cap_intents import read
from score_continuous_fullness_edits import editing_functions, grade_tasks


def evaluate(args):
    args.references = args.root / "references"
    visited = set()
    for cohort, directory in (
        ("original", "field_interior_replay"),
        ("replication", "midpoint_replication/fields"),
    ):
        args.fields = args.root / directory
        cases = read(args.fields / "protocol.json")["cases"]
        if len(set(cases)) != 4 or visited.intersection(cases):
            raise ValueError("Changed four-design cohorts")
        visited.update(cases)
        for rank, gid in enumerate(cases, 1):
            execute, target, _ = editing_functions(args, gid)
            for truth in (1.025, 1.075, 1.125, 1.175):
                for choice in (1.0, 1.05, 1.1, 1.15, 1.2, truth):
                    grade = grade_tasks(execute, target, choice, truth)
                    yield {
                        "cohort": cohort,
                        "design": rank,
                        "ratio": truth,
                        "choice": choice,
                        "supplied": int(choice == truth),
                        "repair": int(grade["repair"]["pass"]),
                        "edit": int(grade["edit"]["pass"]),
                        "joint": int(grade["joint"]),
                        "repair_boundary_mm": grade["repair"]["boundary_mm"],
                        "edit_boundary_mm": grade["edit"]["boundary_mm"],
                    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dataset", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    rows = list(evaluate(args))
    if len(rows) != 192:
        raise ValueError("Incomplete off-grid controls")
    with args.output.open("x", newline="") as output:
        writer = csv.DictWriter(output, rows[0])
        writer.writeheader()
        writer.writerows(rows)
