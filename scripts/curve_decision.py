"""Apply the frozen development rules to exact sums, before rounding table means."""

import argparse
import json
from pathlib import Path

from check_bounded_evidence import run as check_bounded
from check_plan_evidence import run as check_original
from compare_vertex_transfer import inputs
from draw_port_stream import checked

FIELDS = ("verified", "complete", "joint", "t1_fail", "iou_ppm", "f1_ppm")


def decisions(rows, bounded):
    methods = {"free", "shape", "graph"}
    if bounded:
        methods.update(("bounded_graph", "bounded_shape"))
    if len(rows) != 500 or any(set(r) != methods for r in rows):
        raise ValueError("Expect all development designs and arms")
    sums = {m: {f: sum(r[m][f] for r in rows) for f in FIELDS} for m in methods}

    def compare(a, b, keep):
        delta = {k: sums[a][k] - sums[b][k] for k in FIELDS}
        tests = {"verified": delta["verified"] > 0}
        if keep:
            tests.update({f: delta[f] >= 0 for f in ("joint", "iou_ppm", "f1_ppm")})
            tests["t1_fail"] = delta["t1_fail"] <= 0
        else:
            tests["complete"] = delta["complete"] > 0
        return {
            "method": a,
            "control": b,
            "sums_delta": delta,
            "failed": [k for k, v in tests.items() if not v],
        }

    a = compare("graph", "free", True)
    b = compare("graph", "shape", False)
    result = {
        "n": len(rows),
        "original": [a, b],
        "advance_graph": not (a["failed"] or b["failed"]),
    }
    if bounded:
        c = compare("bounded_graph", "graph", True)
        d = compare("bounded_graph", "bounded_shape", False)
        result.update(
            guarded=[c, d],
            center_eligible=not c["failed"],
            assignment_beats_shape=not d["failed"],
        )
    return result


def run(root, bounded):
    check_original(root, "curves", False, False)
    if bounded:
        check_bounded(root, False)
    folder, code = (
        ("bounded_grade", "grade_bounded_centers")
        if bounded
        else ("curve_grade", "grade_curve_assignment")
    )
    out = root / folder
    files = inputs(out, "all", code)[1]
    return decisions([checked(out, files, i)["scores"] for i in range(1, 501)], bounded)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--bounded", action="store_true")
    args = p.parse_args()
    print(json.dumps(run(**vars(args)), sort_keys=True))
