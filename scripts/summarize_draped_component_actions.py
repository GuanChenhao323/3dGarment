"""Summarize panel identification, split structure and downstream actions on the same garments."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from summarize_sleeve_material_repair import read as table
from test_published_single_gather_edits import atomic_table


def run(a):
    scores = table(a.actions / "scores.csv")
    rows = []
    for r in scores:
        rank = int(r["rank"])
        d = read(a.measurements / f"r{rank:03}.json")
        part = [x for x in d["diagnostics"] if x["method"] == r["method"]]
        if not part:
            continue
        if len(part) != 4 or len({x["panel"] for x in part}) != 4:
            raise ValueError("Expected the four sleeve panels")
        intersect = sum(x["intersection_mm2"] for x in part)
        union = sum(x["union_mm2"] for x in part)
        errors = [abs(x["predicted_mm2"] / x["complete_mm2"] - 1) for x in part]
        rows.append(
            {
                **{
                    k: r[k]
                    for k in ("rank", "method", "returned", "side_correct", "joint")
                },
                **{
                    k: d.get(k)
                    for k in (
                        "export_parts",
                        "template_parts",
                        "isomorphisms",
                        "duplicates",
                        "template_loops",
                        "drape_loops",
                    )
                },
                "permutation_errors": d.get("permutation_mismatches", {}).get(
                    r["method"]
                ),
                "intersection_mm2": intersect,
                "union_mm2": union,
                "iou": intersect / union,
                "max_area_relative_error": max(errors),
            }
        )
    atomic_table(a.out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("measurements", "actions", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
