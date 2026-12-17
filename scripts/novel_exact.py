"""Trace exact novel contours through assignment and reachable lengths."""

import argparse
from pathlib import Path

from audit_edge_assignment import classify
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from edge_assignment_gap import inspect
from free_boundary_lengths import restore
from plan_conditional_links import private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference

from sewable.gen.stitch_program import compact

SOURCES = {
    "full_incidence": "full_incidence",
    "cone_grade": "grade_cone",
    "cone_draw": "draw_cone",
    "order_allocation": "audit_order_allocation",
}
METHODS = ("separate", "interval", "erase", "ease_count")


def audit(item, grade, dt, gt):
    if not grade["valid"] or grade["complete"]:
        raise ValueError("Unexpected selection")
    initial = parse_output(compact(item["drawing"]["geometry"]), "geometry")[0]
    final = restore(initial, **item["solution"]["step"])
    result = {}
    for prefix, x in (("initial", initial), ("final", final)):
        witness = inspect(x, gt)
        if prefix == "initial" and witness["matched"] != grade["matched"]:
            raise ValueError("Changed matching")
        full = int(witness["matched"] == len(gt.stitches))
        if full != grade["complete" if prefix == "initial" else "post_complete"]:
            raise ValueError("Changed coverage")
        label = classify(
            {"incidence": 1, "matched": witness["matched"], "complete": full}, witness
        )
        result.update(
            {
                prefix + "_" + k: int(k == label)
                for k in ("panel", "edge", "tied", "limited", "complete")
            }
        )
    return {
        **result,
        "unblocked": dt["endpoint_any"],
        "length": dt["possible"],
        "program": dt["rule_any"],
        "joint": dt["joint_any"],
    }


def run(root, paired, refs, first, published):
    private(root)
    sources = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    (m, f), (p, g), (_, h), (q, j) = sources.values()
    if (
        m["sources"]["cone_grade"] != digest(root / "cone_grade/all/done.json")
        or p["sources"]["cone_draw"] != q["sources"]["cone_draw"]
        or p["sources"]["cone_draw"] != digest(root / "cone_draw/all/done.json")
        or p["refs"] != digest(refs)
        or p["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Changed sources")
    targets = cohort(paired, refs)
    rows = []
    for i in range(1, 501):
        r = checked(root / "full_incidence", f, i)
        if r["target"] == "seen" or not r["totals"]["exact"]:
            continue
        name = f"case_{i:03d}.json"
        z = checked(root / "cone_grade", g, i)
        c = checked(root / "cone_draw", h, i)
        t = checked(root / "order_allocation", j, i)
        if (
            r["input"][2] != g[name]
            or h[name] != z["input"]["cone_draw"]
            or h[name] != t["input"]["cone_draw"]
        ):
            raise ValueError("Unpaired")
        gt = reference(targets[i - 1])[0]
        rows.append(
            {
                k: audit(
                    c["entries"][c["owners"][k]],
                    z["scores"][k],
                    t["scores"][k]["after"],
                    gt,
                )
                for k in METHODS
            }
        )
        if first:
            break
    if len(rows) != (1 if first else 4):
        raise ValueError("Different subset")
    summary = [
        {
            "method": k,
            "n": len(rows),
            **{v: sum(x[k][v] for x in rows) for v in rows[0][k]},
        }
        for k in METHODS
    ]
    raw = render(summary)
    if published and raw != Path("reports/novel_exact.csv").read_bytes():
        raise ValueError("Changed table")
    print(raw.decode(), end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
