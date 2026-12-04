"""Combine both corrupt sides per design and check the placement guard against its reference."""

import argparse
from collections import defaultdict
from pathlib import Path

from summarize_complete_published_frozen import read
from trace_sleeve_decisions_to_edits import save


def run(a):
    source = read(a.input)
    rows = {
        (r["rank"], r["history"], r["damage"], r["challenge"], r["method"]): r
        for r in source
    }
    designs = {k[:2] for k in rows}
    levels = ("0.0", "0.25", "0.5", "1.0", "2.0", "to_opposite")
    methods = ("paper", "placement", "guarded", "source_ruler_bit")
    if a.round_export:
        levels = ("0.0", "0.1", "0.5", "1.0", "2.0", "5.0")
        methods = (*methods, "matched_grid", "matched_tie_query")
    keys = {
        (*d, s, c, m)
        for d in designs
        for s in ("left", "right")
        for c in levels
        for m in methods
    }
    if len(rows) != len(source) or set(rows) != keys:
        raise ValueError("Duplicate or incomplete stress test")
    summary = defaultdict(list)
    flips = []
    for rank, h in sorted(designs, key=lambda x: (int(x[0]), x[1])):
        for level in levels:
            for method in methods:
                group = []
                for s in ("left", "right"):
                    r = rows[rank, h, s, level, method]
                    source = rows[rank, h, s, level, "source_ruler_bit"]
                    ref = rows[rank, h, s, "0.0", "placement"]
                    if int(r["joint"]) != int(r["repair"]) * int(r["edit"]):
                        raise ValueError("Malformed joint grade")
                    if method == "guarded" and r["available"] == "1":
                        control = (
                            source
                            if r["ask"] == "1"
                            else rows[rank, h, s, level, "placement"]
                        )
                        if any(
                            r[k] != control[k] for k in ("selected", "repair", "edit")
                        ):
                            raise ValueError("Guard differs from chosen action")
                        if r["ask"] == "0" and r["selected"] != ref["selected"]:
                            raise ValueError("Margin certificate failed")
                    group.append(r)
                summary[level, method].append(group)
        ref = [rows[rank, h, s, "0.0", "placement"] for s in ("left", "right")]
        flips.append(
            {
                "rank": rank,
                "history": h,
                "available": int(all(r["available"] == "1" for r in ref)),
                "left_first_flip_mm": ref[0].get("first_flip_on_path_mm"),
                "right_first_flip_mm": ref[1].get("first_flip_on_path_mm"),
            }
        )
    out = []
    for c in levels:
        for m in methods:
            groups = summary[c, m]
            flat = [r for g in groups for r in g]
            out.append(
                {
                    "challenge": c,
                    "method": m,
                    "designs": len(groups),
                    "available": sum(
                        all(r["available"] == "1" for r in g) for g in groups
                    ),
                    "source_queries": sum(int(r["ask"]) for r in flat),
                    "available_receipts": sum(int(r["available"]) for r in flat),
                    "paired_repairs": sum(
                        all(r["repair"] == "1" for r in g) for g in groups
                    ),
                    "paired_edits": sum(
                        all(r["edit"] == "1" for r in g) for g in groups
                    ),
                    "paired_joint": sum(
                        all(r["joint"] == "1" for r in g) for g in groups
                    ),
                    "receipt_joint": sum(int(r["joint"]) for r in flat),
                }
            )
    if a.round_export:
        for row, r0 in zip(
            flips, sorted(designs, key=lambda x: (int(x[0]), x[1])), strict=True
        ):
            for side in ("left", "right"):
                del row[side + "_first_flip_mm"]
                for step in levels:
                    row[side + "_moved_mm_at_" + step] = rows[
                        r0 + (side, step, "placement")
                    ].get("moved_mm")
    save(a.flips, flips)
    save(a.summary, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "flips", "summary"):
        p.add_argument(name, type=Path)
    p.add_argument("--round-export", action="store_true")
    run(p.parse_args())
