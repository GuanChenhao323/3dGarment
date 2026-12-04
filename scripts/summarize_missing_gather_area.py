"""Aggregate continuous recovery on the frozen unilateral cohort, including abstentions."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from summarize_sleeve_material_repair import read, save


def summarize(scores, contacts, out):
    cohort = {r["rank"]: r for r in read(contacts)}
    by_method = defaultdict(dict)
    for r in read(scores):
        rank = r["rank"]
        if rank not in cohort or rank in by_method[r["method"]]:
            raise ValueError("Unregistered or repeated source")
        expected_side = {"01": "right", "10": "left"}[cohort[rank]["source"]]
        correct = r["selected"] == expected_side
        if (
            r["source_side"] != expected_side
            or int(r["side_correct"]) != correct
            or int(r["joint"]) != int(r["repair"]) * int(r["edit"])
        ):
            raise ValueError("Inconsistent side or action grade")
        by_method[r["method"]][rank] = r
    reference = by_method["draped_panels"]
    if not reference or any(set(rows) != set(cohort) for rows in by_method.values()):
        raise ValueError("Incomplete method roster")
    records = []
    for method, rows in sorted(by_method.items()):
        for subset in ("all", "collision_free"):
            group = [
                r for rank, r in rows.items()
                if subset == "all" or cohort[rank]["valid"] == "1"
            ]
            errors = [abs(float(r["q"]) - float(r["source_q"])) for r in group if r["q"]]
            mm = [float(r["repair_mm"]) for r in group if r["repair_mm"]]
            edits = [float(r["edit_mm"]) for r in group if r["edit_mm"]]
            diffs = [int(r["joint"]) - int(reference[r["rank"]]["joint"]) for r in group]
            records.append({
                "subset": subset, "method": method, "designs": len(group),
                "side_correct": sum(int(r["side_correct"]) for r in group),
                "amount_returned": len(errors),
                "repair": sum(int(r["repair"]) for r in group),
                "edit": sum(int(r["edit"]) for r in group),
                "joint": sum(int(r["joint"]) for r in group),
                "median_absolute_q_error": median(errors) if errors else None,
                "scored_repairs": len(mm), "median_repair_mm": median(mm) if mm else None,
                "scored_edits": len(edits), "median_edit_mm": median(edits) if edits else None,
                "gained_vs_draped_panels": diffs.count(1),
                "lost_vs_draped_panels": diffs.count(-1),
            })
    save(out, records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scores", "contacts", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    summarize(args.scores, args.contacts, args.out)
