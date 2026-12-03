"""Summarize same-input editing methods and representation-independent sleeve evidence."""

import argparse
import csv
from pathlib import Path
from statistics import median

from allocate_sleeve_question_bits import write


def nums(rows, key):
    return [float(r[key]) for r in rows if r.get(key) not in ("", None)]


def mid(xs):
    return median(xs) if xs else None


def summarize(rows):
    out = []
    for m in dict.fromkeys(r["method"] for r in rows):
        for mode in ("intact", "received", "archived", "all"):
            s = [
                r
                for r in rows
                if r["method"] == m and (mode == "all" or r["mode"] == mode)
            ]
            n = len(s)
            assert n == (72 if mode == "all" else 24)
            keys = {(r["rank"], r["history"], r["mode"]) for r in s}
            if len(keys) != n:
                raise ValueError("Duplicate source handoff")
            valid = [r for r in s if r["status"] == "scored"]
            caps = [
                abs(float(r["cap_ratio"]) - float(r["target_cap_ratio"]))
                for r in valid
                if r.get("cap_ratio") and r.get("target_cap_ratio")
            ]
            reaches = nums(valid, "reach_error_mm")
            lower = nums(valid, "sleeve_diameter_lower_mm")
            out.append(
                {
                    "method": m,
                    "mode": mode,
                    "n": n,
                    "scored": len(valid),
                    "same_stitch_counts": int(
                        sum(nums(valid, "same_panel_stitch_graph"))
                    ),
                    "same_adjacency": int(sum(nums(valid, "same_named_adjacency"))),
                    "strict_pass": int(sum(nums(valid, "reorigin_full"))),
                    "cap_readable": len(caps),
                    "median_cap_ratio_error": mid(caps),
                    "reach_readable": len(reaches),
                    "median_reach_error_mm": mid(reaches),
                    "sleeve_diameter_lb_median_mm": mid(lower),
                    "sleeve_diameter_certified_fail": sum(x > 3 for x in lower),
                    "rigid_pass": sum(
                        r.get("rigid_sleeves") == "certified_pass" for r in valid
                    ),
                    "rigid_unresolved": sum(
                        r.get("rigid_sleeves") == "unresolved" for r in valid
                    ),
                    "missing_sleeves": sum(
                        r.get("rigid_sleeves") == "missing" for r in valid
                    ),
                }
            )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with a.scores.open() as stream:
        rows = list(csv.DictReader(stream))
    if "rigid_sleeves" not in rows[0]:
        raise ValueError("Use the rigid-audited scores")
    write(a.out, summarize(rows))
