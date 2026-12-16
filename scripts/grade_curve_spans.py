"""Inspect sealed two-cut predictions under a fixed panel assignment."""

import argparse
import math
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from curve_span_search import MODES, materialize
from decode_jacket_headers import ARMS, folder
from direct_gather_mode import finish
from draw_port_stream import checked
from external_8b_capacity import GRADES, archived, population
from grade_external_8b import truth
from grade_jacket_headers import streams
from guard_cut_geometry import failures
from jacket_edge_roles import gaps
from predict_stitch_program import digest, record_json
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from score_stitch_program import parse_output
from seam_fragments import signature
from stitch_topology import decoded

from sewable.core.pattern import Stitch
from sewable.eval.metrics import (
    match_edges,
    match_panels,
    panel_outline,
    polygon_centroid,
    stitch_f1,
)


def supported(vertices, additions, ref, tol):
    # Measure marginal support at this tolerance, not absolute endpoint recall.
    near = cdist(vertices, ref).min(axis=0) <= tol
    valid = cdist(additions, ref)[:, ~near] <= tol
    i, j = linear_sum_assignment(valid.astype(int), maximize=True)
    return int(valid[i, j].sum())


def landmarks(p, r, g, assignment):
    h = r["hub"]
    t = assignment[h]
    q = p.panels[h]
    z = g.panels[t]
    points = {
        i for s in g.stitches for n, e in (s.a, s.b) if n == t for i in z.endpoints[e]
    }
    cent = polygon_centroid(panel_outline(q))
    ref = z.vertices[sorted(points)] - polygon_centroid(panel_outline(z))
    new = np.stack([q.edges[i].point(u) for i, u in r["cuts"]]) - cent
    return {f"near_{d}": supported(q.vertices - cent, new, ref, d) for d in (5, 10, 20)}


def evaluate(p, g, variants, base, old):
    if set(variants) != set(MODES):
        raise ValueError("Unbalanced search")
    m = match_panels(p, g)
    ids = {a: b for a, b, _ in m["pairs"]}
    if len(ids) != 3:
        raise ValueError("Incomplete panel matching")
    result = {}
    ref = gaps(decoded(g))
    for k in ("raw", "edited", *MODES):
        coords = {"near_5": 0, "near_10": 0, "near_20": 0}
        drift = 0.0
        if k == "raw":
            q = p
        elif k == "edited":
            q = p.copy()
            q.stitches = [Stitch(tuple(a), tuple(b)) for a, b in base]
        else:
            r = variants[k]
            q, drift = materialize(p, r)
            coords = landmarks(p, r, g, ids)
        if len(q.stitches) != 4:
            raise ValueError("Changed seam count")
        matched = stitch_f1(q, g, matching=m)["tp"]
        tight = stitch_f1(q, g, matching=m, edge_max_cost_mm=20.0)["tp"]
        mapped = {
            (b, i)
            for a, b in ids.items()
            for i in match_edges(q.panels[a], g.panels[b]).values()
        }
        available = sum(s.a in mapped and s.b in mapped for s in g.stitches)
        if not 0 <= tight <= matched <= available <= 4:
            raise ValueError("Impossible match")
        row = dict(
            matched=matched,
            available=available,
            tight=tight,
            complete=int(matched == 4),
            cut=int(not failures(q)),
            gaps=int(gaps(decoded(q)) == ref),
            drift_nm=math.ceil(drift * 1e6),
            added=2 * int(k in MODES),
            **coords,
        )
        if k not in MODES and any(
            old[k][f] != row[f] for f in ("matched", "complete", "gaps")
        ):
            raise ValueError("Prior score drift")
        result[k] = row
    return result


def summarize(rows):
    totals = []
    pairs = []
    for arm in ARMS:
        data = [x["results"][arm] for x in rows]
        for k, values in data[0].items():
            sums = {
                f: (max if f == "drift_nm" else sum)(r[k][f] for r in data)
                for f in values
            }
            totals.append(
                dict(
                    support="all",
                    method=arm + "_" + k,
                    n=len(data),
                    joins=4 * len(data),
                    **sums,
                )
            )
            if k == "adaptive":
                continue
            for f in ("matched", "tight", "cut", "near_10", "available"):
                diffs = [r["adaptive"][f] - r[k][f] for r in data]
                pairs.append(
                    {
                        "support": "all",
                        "method": arm + "_adaptive",
                        "control": arm + "_" + k,
                        "metric": f,
                        "n": len(data),
                        "higher": sum(v > 0 for v in diffs),
                        "lower": sum(v < 0 for v in diffs),
                        "tied": diffs.count(0),
                        "delta": sum(diffs),
                    }
                )
    return {"scores.csv": totals, "pairs.csv": pairs}


def run(root, pred, grade, first):
    d = folder(root)
    m, files = inputs(d / "spans", "all", "predict_curve_spans")
    if (
        m["decoded"] != digest(d / "decoded.json")
        or m["fit"] != digest(d / "rewire/protocol.json")
        or m["plan"] != digest(Path("docs/curve-spans.md"))
        or any(digest(Path("sewable", k + ".py")) != v for k, v in m["modules"].items())
    ):
        raise ValueError("Wrong predictions")
    _, previous = inputs(d / "rewire_grade", "all", "grade_jacket_pairs")
    _, base = inputs(d / "rewire", "all", "learn_jacket_pairs")
    cases, data = streams(root)
    external, pf = population(pred)
    _, tf = archived(grade, GRADES)
    out = d / "span_grade"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "spans": digest(d / "spans/all/done.json"),
            "rewire": digest(d / "rewire/all/done.json"),
            "grade": digest(d / "rewire_grade/all/done.json"),
            "references": GRADES,
            "helpers": signature(
                (
                    "predict_curve_spans",
                    "curve_span_search",
                    "grade_jacket_pairs",
                    "grade_jacket_headers",
                    "jacket_edge_roles",
                    "grade_external_8b",
                    "decode_jacket_headers",
                    "stitch_topology",
                    "guard_cut_geometry",
                    "score_stitch_program",
                )
            ),
            "modules": {
                **m["modules"],
                "eval/metrics": digest(Path("sewable/eval/metrics.py")),
            },
        },
    )
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "grade_curve_spans")[1]
    rows = []
    saved = {}
    for j, c in enumerate(cases[: 2 if first else 16], 1):
        i = c["rank"]
        g = truth(external[i - 1], pf, grade, tf, i)
        old = checked(d / "rewire_grade", previous, j)
        new = checked(d / "spans", files, j)
        control = checked(d / "rewire", base, j)
        if (
            not control["external"] == old["external"] == new["external"] == i
            or len(g.stitches) != 4
        ):
            raise ValueError("Wrong targets")
        row = {"source": h, "rank": j, "external": i, "results": {}}
        for arm in ARMS:
            method = arm + "_both"
            p, _, _ = parse_output(data[j - 1][method]["text"], arm)
            row["results"][arm] = evaluate(
                p,
                g,
                new["results"][arm],
                control["results"][arm]["edited"],
                old["results"][arm],
            )
        name = f"case_{j:03d}.json"
        if pilot and j <= 2 and checked(out, pilot, j) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", saved, summarize(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "pred", "grade"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
