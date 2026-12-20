"""Separate the cost of a compatible panel map from remaining geometric edge errors."""

import argparse
import json
from itertools import permutations
from pathlib import Path

from audit_occupancy import (
    annotated,
    compact,
    expected,
    match,
    parse_output,
    reference,
    rings,
    stitch_f1,
    structure,
)
from grade_assignment_prior import DRAW, LEVELS, checked, cohort, digest, inputs
from report_assignment_prior import load_rows, save

from sewable.eval.metrics import _geoms, chamfer_2d, match_panels


def correspondences(obj, rules, ref):
    sizes, seams = structure(obj)
    ts, te = structure(json.loads(ref["geometry_text"]))
    if len(ts) != 6 or len(sizes) != 6:
        raise ValueError("Only the selected trace")
    target = rings(annotated((ts, te), truth=expected(*reference(ref))), False)
    for perm in permutations(ts):
        mapping = dict(zip(sizes, perm, strict=True))
        if any(sizes[k] != ts[v] for k, v in mapping.items()):
            continue
        renamed = (
            {mapping[k]: n for k, n in sizes.items()},
            [((mapping[a], i), (mapping[b], j), f) for (a, i), (b, j), f in seams],
        )
        left = rings(annotated(renamed, ops=rules), False)
        if match(left, target, fixed=True) == 4:
            yield mapping


def study(drawing, gt, options, known):
    p = parse_output(compact(drawing["geometry"]), "geometry")[0]
    m = match_panels(p, gt)
    direct = {a: b for a, b, _ in m["pairs"]}
    raw = sum(c for _, _, c in m["pairs"])
    costs = {
        (a.name, b.name): float(chamfer_2d(a.samples, b.samples))
        for a in _geoms(p, 2.0, "centroid")
        for b in _geoms(gt, 2.0, "centroid")
    }
    best = min(options, key=lambda x: sum(costs[u] for u in x.items()))
    fixed = {"pairs": [(a, b, costs[a, b]) for a, b in best.items()]}
    correct = sum(c for _, _, c in fixed["pairs"])
    switched = [k for k, v in best.items() if direct[k] != v]
    a = stitch_f1(p, gt, m)["tp"]
    b = stitch_f1(p, gt, fixed)["tp"]
    if (
        a != known["matched"]
        or correct < raw - 1e-7
        or (direct in options) != (known["fixed_panel_level"] == 4)
    ):
        raise ValueError("Assignment replay")
    return {
        "maps": len(options),
        "different_panels": len(switched),
        "optimal_mm": round(raw, 6),
        "compatible_mm": round(correct, 6),
        "gap_mm": round(correct - raw, 6),
        "matched": a,
        "forced_panel_tp": b,
    }


def run(root, paired, refs, published):
    rows = load_rows(root)
    (r,) = [r for r in rows if r["shared"]]
    folder = root / "assignment_prior"
    _, idx = inputs(folder, "all", "draw_assignment_prior")
    m, _ = inputs(root / "assignment_grade", "all", "grade_assignment_prior")
    i = r["rank"]
    if not (
        digest(folder / "all/done.json") == DRAW
        and idx[f"case_{i:03d}.json"] == r["input"][0]
        and digest(refs) == m["refs"]
        and digest(paired / "paired.json") == m["paired"]
    ):
        raise ValueError("Source")
    d = checked(folder, idx, i)
    j = d["runs"]["global"]
    if j != d["runs"]["unary"] or j == 0:
        raise ValueError("Different plan")
    item = d["programs"][j]
    ref = cohort(paired, refs)[i - 1]
    gt, _ = reference(ref)
    options = list(
        correspondences(
            item["drawings"]["free"]["geometry"], item["rules"]["original"], ref
        )
    )
    if not options:
        raise ValueError("Lost structural hit")
    result = [
        {"decoder": k, **study(item["drawings"][k], gt, options, r["shared"][k])}
        for k in LEVELS
        if k in r["shared"]
    ]
    save(root / "assignment_grade/all", {"assignprior_maps.csv": result}, published)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
