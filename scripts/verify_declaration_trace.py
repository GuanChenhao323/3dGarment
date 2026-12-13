"""Reproduce cross-archive statements which cannot be inferred from marginal tables."""

import argparse
from collections import Counter
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked


def run(native, trace, errors, probe, draw, grade):
    roots = (native, trace, errors, probe, draw, grade)
    scripts = (
        "audit_reference_tolerance",
        "trace_native_declarations",
        "attribute_program_errors",
        "probe_feed_quantiles",
        "draw_feed_interval",
        "grade_feed_interval",
    )
    all_files = []
    for p, name in zip(roots, scripts, strict=True):
        _, full = inputs(p, "all", name)
        _, pilot = inputs(p, "first", name)
        if any(full[k] != v for k, v in pilot.items() if k.startswith("case_")):
            raise ValueError("Pilot differs")
        if sum(k.startswith("case_") for k in full) != 500:
            raise ValueError("Incomplete archive")
        all_files.append(full)
    stats = Counter()
    for i in range(1, 501):
        f = f"case_{i:03d}.json"
        t, a, e, h, d, g = [
            checked(p, x, i) for p, x in zip(roots, all_files, strict=True)
        ]
        if (
            a["input"] != all_files[0][f]
            or e["input"][0] != all_files[1][f]
            or h["input"][-1] != all_files[2][f]
            or d["input"][2] != e["input"][1]
            or g["input"][0] != all_files[4][f]
        ):
            raise ValueError("Different cases")
        if e["complete"] != g["scores"]["base"]["complete"] or t["exact"] != g["exact"]:
            raise ValueError("Different subsets")
        stats["both"] += t["exact"] * e["complete"]
        stats["complete_native_fail"] += e["complete"] * (1 - t["native"]["directed"])
        if t["exact"] and t["self_directed"] != t["native"]["directed"]:
            raise ValueError("Self match")
        for s in a["seams"]:
            for j, (raw, stored, factor, shape, both) in enumerate(s["masks"]):
                stats[f"spec_changes_{j}"] += raw != stored
                stats[f"factor_changes_{j}"] += stored != factor or shape != both
        if d["intervals"]:
            stats["predicted_gather"] += 1
            stats["multiple"] += len(d["intervals"]["individual"]) > 1
            stats["same"] += d["owners"]["shared"] == d["owners"]["individual"]
            left, right = d["intervals"]["shared"]
            if not all(
                b - a + 1e-9 >= right - left > 0
                for a, b in d["intervals"]["individual"]
            ):
                raise ValueError("Shared interval wider than a marginal optimum")
        for m in ("individual", "shared"):
            cur = g["scores"][m]
            base = g["scores"]["base"]
            delta = cur["verified"] - base["verified"]
            stats[m + "_gain"] += delta > 0
            stats[m + "_loss"] += delta < 0
            if delta:
                stats[m + "_changed_completeness"] += (
                    cur["complete"] != base["complete"]
                )
                stats[m + "_same_pinned_count"] += (
                    cur["pinned_over"] == base["pinned_over"]
                )
    print(dict(stats))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("native", "trace", "errors", "probe", "draw", "grade"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
