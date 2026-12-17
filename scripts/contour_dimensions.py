"""Diagnose assignment ambiguity and oracle changes of local panel dimensions."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from cross_generator_coverage import SOURCES
from draw_port_stream import checked
from grade_redraw import CROSS
from marginal_draw import seal
from match_witness import BUDGET, EPS, assign, blocks, minimum, total
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from redraw_drafts import DRAW
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from stitch_topology import structure

from sewable.eval.metrics import _edge_samples, _geoms, chamfer_2d, resample_closed
from sewable.gen.stitch_program import compact

ARMS = ("original", "common", "rotated", "perimeter", "box")
FILES = {
    "cross_generator": "cross_generator_coverage",
    "ordered_radius": "audit_neutral_order",
    "draw": "draw_conditional_links",
    "neutral_grade": "grade_neutral_joint",
}
GROUPS = {"exact": 177, "miss": 49, "other": 128, "panel": 45, "edge": 1, "complete": 3}


def dimensions(poly):
    extent = np.ptp(poly, axis=0)
    length = np.linalg.norm(np.roll(poly, 1, axis=0) - poly, axis=1).sum()
    if not (length > 0 and extent.min() > 0 and np.isfinite(length)):
        raise ValueError("Invalid outline")
    return length, extent


def factors(left, right, mapping):
    n = len(left)
    if len(right) != n or sorted(mapping) != list(range(n)):
        raise ValueError("Invalid panel map")
    a, x = map(np.array, zip(*(dimensions(p) for p in left), strict=True))
    b, y = map(np.array, zip(*(dimensions(right[j]) for j in mapping), strict=True))
    per = (b / a)[:, None]
    return {
        "original": np.ones((n, 1)),
        "common": np.full((n, 1), b.sum() / a.sum()),
        "rotated": np.roll(per, 1, axis=0),
        "perimeter": per,
        "box": y / x,
    }


def matrix(left, right):
    a = np.array([[chamfer_2d(u, v) for v in right] for u in left])
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite distances")
    return a


def outline_assignment(parts, pn, gn, c):
    original = assign(c)
    best, v = minimum(parts, pn, gn, c)
    gap = best - total(c, original)
    if gap < -EPS:
        raise ValueError("Inconsistent assignment")
    return tuple(j for _, j in original), tuple(j for _, j in v), max(0.0, gap)


def proximity(base, signed, left, right):
    swapped = [
        (i, j, k) for i, (j, k) in enumerate(zip(base, signed, strict=True)) if j != k
    ]
    inverse = {j: i for i, j in enumerate(base)}
    tgt = max((chamfer_2d(right[j], right[k]) for _, j, k in swapped), default=0.0)
    src = max(
        (chamfer_2d(left[i], left[inverse[k]]) for i, _, k in swapped), default=0.0
    )
    return len(swapped), src, tgt


def rematch(pn, gn, left, right, g, t, pairs, scale):
    addr = {}
    for i, j in pairs:
        c = matrix([edge * scale[i] for edge in left[i]], right[j])
        for a, b in assign(c):
            addr[pn[i], a] = (gn[j], b)
    target = {frozenset((a, b)) for a, b, _ in t[1]}
    if len(target) != len(t[1]) or len(g[1]) != len(target):
        raise ValueError("Invalid stitch count")
    return sum(frozenset((addr.get(u), addr.get(v))) in target for u, v, _ in g[1])


def evaluate(ref, draw, o, raw):
    d = draw["drawings"][draw["owners"]["joint"]]["free"]["drawing"]
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    gt = reference(ref)[0]
    g = structure(obj)
    t = structure(json.loads(ref["geometry_text"]))
    parts = blocks(g, t)
    lft, rgt = [_geoms(x, 2.0, "centroid") for x in (p, gt)]
    pn, gn = ([a.name for a in geom] for geom in (lft, rgt))
    u, v = ([a.poly for a in geom] for geom in (lft, rgt))
    left, right = ([a.samples for a in geom] for geom in (lft, rgt))
    c = matrix(left, right)
    base, signed, gap = outline_assignment(parts, pn, gn, c)
    fine = matrix(
        [resample_closed(a, 1.0) for a in u], [resample_closed(a, 1.0) for a in v]
    )
    _, _, fine_gap = outline_assignment(parts, pn, gn, fine)
    incidence = o["witness"]["panel_gap"] if o["witness"] else 0.0
    if gap + 1e-6 < incidence or (incidence > EPS) != (o["reason"] == "panel"):
        raise ValueError("Incidence minimum incompatible with signed optimum")
    count, pred, target = proximity(base, signed, left, right)
    endpoint = o["scores"]["interval"]["endpoint_any"]
    close = bool(count and target <= BUDGET)
    tiny = gap <= BUDGET
    metrics = {
        "small_incidence": int(incidence <= BUDGET),
        "small_signed": int(tiny),
        "small_fine": int(fine_gap <= BUDGET),
        "resolution_change": int(tiny != (fine_gap <= BUDGET)),
        "displaced": count,
        "changed": int(count > 0),
        "pred_close": int(count > 0 and pred <= BUDGET),
        "target_close": int(close),
        "ambiguous": int(close and tiny),
        "escape": endpoint,
        "ambiguous_escape": int(close and tiny and endpoint),
        **{f"target_le_{x}": int(count > 0 and target <= x) for x in (1, 2, 5, 10)},
    }
    a, b = (
        [_edge_samples(pattern.panels[e.name], e.centroid) for e in geom]
        for pattern, geom in [(p, lft), (gt, rgt)]
    )
    values = {}
    for k, sc in factors(u, v, signed).items():
        cost = (
            c
            if k == "original"
            else matrix(
                [
                    resample_closed(poly * factor, 2.0)
                    for poly, factor in zip(u, sc, strict=True)
                ],
                right,
            )
        )
        pairs = assign(cost)
        hits = rematch(pn, gn, a, b, g, t, pairs, sc)
        values[k] = {"matched": hits, "complete": int(hits == len(t[1]))}
    if any(z != raw[k] for k, z in values["original"].items()):
        raise ValueError("Original match not reproduced")
    return {
        "scores": values,
        "metrics": metrics,
        "measure_um": [
            round(1000 * x) for x in (incidence, gap, fine_gap, pred, target)
        ],
    }


def decision(scores, ambiguous):
    index = {(r["support"], r["arm"]): r for r in scores}
    baseline = max(index["exact", k]["complete"] for k in ("common", "rotated"))

    def eligible(k):
        z = index["exact", k]
        return int(
            index["panel", k]["gain"] >= 10
            and z["gain"] - z["loss"] >= 5
            and z["complete"] > baseline
        )

    per, box = map(eligible, ("perimeter", "box"))
    return {
        "perimeter": per,
        "box": box,
        "ambiguity": int(ambiguous * 2 >= 45),
        "next": "perimeter" if per else "box" if box else "length",
    }


def tables(rows):
    metrics = []
    scores = []
    for tag, n in GROUPS.items():
        group = [r for r in rows if tag in r["tags"]]
        if len(group) != n:
            raise ValueError("Different subset " + tag)
        m = {
            "support": tag,
            "n": n,
            **{k: sum(r["metrics"][k] for r in group) for k in group[0]["metrics"]},
        }
        for j, key in enumerate(("incidence", "signed", "fine", "pred", "target")):
            m["median_" + key + "_um"] = round(
                float(np.median([r["measure_um"][j] for r in group]))
            )
        metrics.append(m)
        for arm in ARMS:
            data = [r["scores"] for r in group]
            delta = [v[arm]["complete"] - v["original"]["complete"] for v in data]
            scores.append(
                {
                    "support": tag,
                    "arm": arm,
                    "n": n,
                    "matched": sum(v[arm]["matched"] for v in data),
                    "complete": sum(v[arm]["complete"] for v in data),
                    "gain": delta.count(1),
                    "loss": delta.count(-1),
                }
            )
    panel = next(m for m in metrics if m["support"] == "panel")
    return {
        "contour_ambiguity.csv": metrics,
        "dimension_matches.csv": scores,
        "dimension_decision.csv": [decision(scores, panel["ambiguous"])],
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    n = src["neutral_grade"][0]
    if not (
        h["draw"] == DRAW
        and h["cross_generator"] == CROSS
        and h["ordered_radius"] == SOURCES["ordered_radius"][1]
        and n["refs"] == digest(refs)
        and n["paired"] == digest(paired / "paired.json")
        and h["neutral_grade"] == src["ordered_radius"][0]["sources"]["neutral_grade"]
    ):
        raise ValueError("Changed archives")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "plan": digest(Path("docs/contour-dimensions.md")),
        "helpers": {
            **src["ordered_radius"][0]["helpers"],
            **signature(
                (
                    *FILES.values(),
                    "grade_redraw",
                    "redraw_drafts",
                    "marginal_draw",
                    "match_witness",
                    "score_coupled_images",
                    "check_plan_evidence",
                    "score_stitch_program",
                )
            ),
        },
        "metrics": digest(Path("sewable/eval/metrics.py")),
    }
    out = root / "contour_dimensions"
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if old != stamp or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Changed summaries")
        print("Verified dimension audit")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        c, o, d, g = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not (
            sig["ordered_radius"] == c["input"]["ordered_radius"]
            and sig["draw"] == o["input"]["draw"] == g["input"]["draw"]
            and sig["neutral_grade"] == o["input"]["neutral_grade"]
            and c["parent"] == o["reason"]
            and c["scores"]["menu"]["exact"] == o["exact"]
        ):
            raise ValueError("Misaligned design")
        r = {"rank": i, "input": sig, "tags": []}
        if o["exact"]:
            r["tags"] = (
                ["exact", "other"]
                if c["scores"]["menu"]["complete"]
                else ["exact", "miss", o["reason"]]
            )
            r.update(evaluate(truth[i - 1], d, o, g["scores"]["raw"]))
        rows.append(r)
        if i % 25 == 0:
            print("checked", i, flush=True)
    summary = {} if first else tables(rows)
    seal(out, stamp, rows, first, summary)
    if not first:
        print(render(summary["dimension_decision.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
