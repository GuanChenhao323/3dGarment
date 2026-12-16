"""Report aggregate attachment and intersection diagnostics after trajectory audit."""

import argparse
import csv
import sys
from pathlib import Path
from statistics import median

from assemble_permissions import run
from check_plan_evidence import render


def summary(records):
    parents = {v["sample"]: v for v in records if v["method"] == "parent"}
    edited = [v for v in records if v["method"] != "parent"]
    if (
        len(records) != 20
        or len(parents) != 4
        or len(edited) != 16
        or {x["sample"] for x in edited} != set(parents)
    ):
        raise ValueError("Changed assembly groups")
    result = []
    for label, rows in (("parent", list(parents.values())), ("edits", edited)):
        valid = [r for r in rows if not int(r["failed"])]
        full = [r for r in valid if int(r["frames"]) == 240]
        paired = [r for r in full if int(parents[r["sample"]]["frames"]) == 240]

        def mid(k, full=full):
            return round(median(int(r[k]) for r in full)) if full else ""

        def hit(r, stage):
            return int(r["nonlocal_" + stage]) > 0

        result.append(
            {
                "group": label,
                "n": len(rows),
                "failed": len(rows) - len(valid),
                "full": len(full),
                "converged": sum(int(r["converged"]) for r in full),
                "start_hits": sum(hit(r, "start") for r in full),
                "end_hits": sum(hit(r, "final") for r in full),
                "paired": len(paired),
                "new_end_hits": sum(
                    hit(r, "final") and not hit(parents[r["sample"]], "final")
                    for r in paired
                ),
                "start_median_um": mid("gap_start_um"),
                "end_median_um": mid("gap_final_um"),
                "median_max_um": mid("gap_max_um"),
                "median_p95_strain_ppm": mid("strain_p95_ppm"),
                "median_start_count": mid("nonlocal_start"),
                "median_end_count": mid("nonlocal_final"),
                "initial_inside": sum(int(r["initial_inside"]) > 0 for r in full),
                "body_inside": sum(int(r["min_body_um"]) < 0 for r in full),
            }
        )
    return result


def main(root, published):
    run(root, False, True)
    with (root / "assembly_permissions_240/summary.csv").open() as f:
        table = render(summary(list(csv.DictReader(f))))
    if published and Path("reports/permission_assembly.csv").read_bytes() != table:
        raise ValueError("Changed summary")
    sys.stdout.buffer.write(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--published", action="store_true")
    main(**vars(parser.parse_args()))
