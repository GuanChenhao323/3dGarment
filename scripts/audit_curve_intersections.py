"""Screen archived T1 passes for additional proper line–Bezier crossings only."""

import argparse
import sys
from pathlib import Path

from check_edit_crossings import inspect
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from execute_message_edit import replay
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_stitch_program import parse_output

from sewable.gen.stitch_program import compact


def inspect_design(drawing, step, score):
    q = score["verified"]
    j = score["joint"]
    clean = score["valid"] - score["t1_fail"]
    if not 0 <= j <= q <= clean:
        raise ValueError("Inconsistent acceptance")
    result = {
        "n": 1,
        "screened": clean,
        "verified": q,
        "joint": j,
        "crossed": 0,
        "intersections": 0,
        "flattened": 0,
        "simplified": 0,
        "present_before": 0,
        "verified_crossed": 0,
        "joint_crossed": 0,
    }
    if not clean:
        return result
    p = parse_output(compact(drawing["geometry"]), "geometry")[0]
    solved = replay(p, step)
    if solved is None:
        raise ValueError("Missing accepted shape")
    after = inspect(solved, False)
    if after["crossed"]:
        result.update(
            crossed=1,
            intersections=after["roots"],
            flattened=after["raw"],
            simplified=after["simplified"],
            present_before=inspect(p, False)["crossed"],
            verified_crossed=q,
            joint_crossed=j,
        )
    return result


def screen(root, first, bounded):
    private(root)
    folder, script = (
        ("bounded_grade", "grade_bounded_centers")
        if bounded
        else ("curve_grade", "grade_curve_assignment")
    )
    grade, gf = inputs(root / folder, "all", script)
    sources = {"draw": "draw_conditional_links", "curve_draw": "draw_curve_assignment"}
    if bounded:
        sources.update(bounded_draw="draw_bounded_centers")
    files = {k: inputs(root / k, "all", v)[1] for k, v in sources.items()}
    if any(grade["sources"][k] != digest(root / k / "all/done.json") for k in sources):
        raise ValueError("Stale inputs")
    accumulated = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        row = checked(root / folder, gf, i)
        if any(row["input"][k] != f[name] for k, f in files.items()):
            raise ValueError("Different generation")
        data = {k: checked(root / k, f, i) for k, f in files.items()}
        old = data["draw"]
        base = old["drawings"][old["owners"]["joint"]]["entries"]["separate"]
        drawings = {"free": (base["drawing"], base["solution"])}
        for k in sources:
            if k == "draw":
                continue
            prefix = "bounded_" if k == "bounded_draw" else ""
            for m, v in data[k]["outputs"].items():
                drawings[prefix + m] = (v["closed"]["drawing"], v["solution"])
        if set(drawings) != set(row["scores"]):
            raise ValueError("Different arms")
        for m, (drawing, step) in drawings.items():
            result = inspect_design(drawing, step, row["scores"][m])
            if m not in accumulated:
                accumulated[m] = dict.fromkeys(result, 0)
            for field, value in result.items():
                accumulated[m][field] += value
    return render([dict(method=m, **v) for m, v in accumulated.items()])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--bounded", action="store_true")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    args = ap.parse_args()
    data = screen(args.root, args.first, args.bounded)
    if args.published:
        prefix = "bounded_centers" if args.bounded else "curve_assignment"
        if data != Path("reports", prefix + "_crossings.csv").read_bytes():
            raise ValueError("Published crossing counts changed")
        print("verified supplementary crossing counts", prefix)
    else:
        sys.stdout.buffer.write(data)
