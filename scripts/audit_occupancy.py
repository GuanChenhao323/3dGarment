"""Replay aggregate occupancy scores and locate the shared exact hit's geometric mismatch."""

import argparse
import json
from pathlib import Path

from audit_ordered_instructions import annotated, match, rings
from score_stitch_vertex import compact, panel_iou_cd, parse_output, stitch_f1
from verify_occupancy import (
    checked,
    cohort,
    digest,
    expected,
    inputs,
    private,
    reference,
    render,
    structure,
    tables,
)

GRADE = "66b6c20527453f24a1c4f602f8265760da60d45502d30555802498505f67cc6c"


def diagnose(item, ref):
    geometry = item["drawing"]["geometry"]
    p = parse_output(compact(geometry), "geometry")[0]
    gt, truth = reference(ref)
    shape = panel_iou_cd(p, gt)
    assignment = {a: b for a, b, _ in shape["matching"]["pairs"]}
    sizes, links = structure(geometry)

    def convert(t):
        return assignment[t[0]], t[1]

    mapped = (
        {assignment[a]: n for a, n in sizes.items()},
        [(convert(u), convert(v), f) for u, v, f in links],
    )
    source = annotated(mapped, ops=item["rules"]["original"])
    target = annotated(
        structure(json.loads(ref["geometry_text"])), truth=expected(gt, truth)
    )
    left, right = rings(source, False), rings(target, False)
    if match(left, right) != 4:
        raise ValueError("Lost anonymous hit")
    hits = stitch_f1(p, gt, matching=shape)
    return {
        "panels": len(sizes),
        "stitches": len(links),
        "matched": hits["tp"],
        "fixed_panel_level": match(left, right, fixed=True),
        "same_edges": match(left, right, identity=True),
        "iou_ppm": round(1e6 * shape["iou_mean"]),
        "f1_ppm": round(1e6 * hits["f1"]),
    }


def audit(root, paired, refs):
    private(root)
    v = root / "occupancy_verification"
    d = root / "occupancy_draw"
    m, idx = inputs(v, "all", "verify_occupancy")
    _, draw = inputs(d, "all", "draw_occupancy")
    if not (
        digest(v / "all/done.json") == GRADE
        and digest(d / "all/done.json") == m["inputs"][0]
        and m["refs"] == digest(refs)
        and m["paired"] == digest(paired / "paired.json")
    ):
        raise ValueError("Receipts")
    rows = [checked(v, idx, i) for i in range(1, 501)]
    for k, t in tables(rows, False).items():
        if render(t) != (Path("reports") / k).read_bytes():
            raise ValueError("Changed totals")
    (r,) = [r for r in rows if r["unseen"] and r["exact"]]
    i = r["rank"]
    x = checked(d, draw, i)
    j = r["runs"]["global"]
    if draw[f"case_{i:03d}.json"] != r["input"][0] or j < 1 or j != x["runs"]["global"]:
        raise ValueError("Different program")
    z = diagnose(x["new"][j - 1], cohort(paired, refs)[i - 1])
    if any(z[k] != r["scores"][j]["raw"][k] for k in ("iou_ppm", "f1_ppm")):
        raise ValueError("Replay")
    print(sum(len(r["proofs"]) for r in rows), "additional programs", z)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    audit(**vars(p.parse_args()))
