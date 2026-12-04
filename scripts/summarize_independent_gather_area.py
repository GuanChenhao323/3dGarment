"""Check the complete enrolled denominator and aggregate the disjoint replication."""

import argparse
import json
from pathlib import Path
from statistics import median

from summarize_sleeve_material_repair import read, save


METHODS = (
    "received_plain", "registered", "archived_contour", "draped_panels",
    "archived_contour_ratio", "draped_panels_ratio",
)


def summarize(enrollment, run, out):
    roster = json.loads((enrollment / "protocol.json").read_text())["roster"]
    coverage = read(run / "coverage.csv")
    if [(int(r["rank"]), r["side"]) for r in coverage] != [
        (rank, item["side"]) for rank, item in enumerate(roster, 1)
    ]:
        raise ValueError("Coverage does not match the full frozen cohort")
    available = {r["rank"]: r["side"] for r in coverage if r["status"] == "scored"}
    scores = read(run / "scores.csv") if available else []
    rows = {(r["rank"], r["method"]): r for r in scores}
    if len(rows) != len(scores) or set(rows) != {(n, m) for n in available for m in METHODS}:
        raise ValueError("Missing or duplicated test actions")
    summary = []
    for m in METHODS:
        cases = [rows[n, m] for n in available]
        for r in cases:
            if (r["source_side"] != available[r["rank"]]
                    or int(r["side_correct"]) != (r["selected"] == r["source_side"])
                    or int(r["joint"]) != int(r["repair"]) * int(r["edit"])):
                raise ValueError("Inconsistent source or action")
        mm = [float(r["repair_mm"]) for r in cases if r["repair_mm"]]
        diffs = [int(r["joint"]) - int(rows[r["rank"], "draped_panels"]["joint"]) for r in cases]
        summary.append({
            "method": m, "enrolled": len(roster), "registered_cases": len(cases),
            "unavailable": len(roster) - len(cases),
            "side_correct": sum(int(r["side_correct"]) for r in cases),
            "repair": sum(int(r["repair"]) for r in cases),
            "edit": sum(int(r["edit"]) for r in cases),
            "joint": sum(int(r["joint"]) for r in cases),
            "scored_contours": len(mm), "median_repair_mm": median(mm) if mm else None,
            "gained_vs_absolute": diffs.count(1), "lost_vs_absolute": diffs.count(-1),
        })
    save(out, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("enrollment", "run", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    summarize(args.enrollment, args.run, args.out)
